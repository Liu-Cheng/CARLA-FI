"""Compare local SimLingo FP32 and BF16 forwards on shared offline inputs."""

import argparse
from collections import Counter
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
from unittest.mock import patch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import hydra
import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoProcessor

import mrfi
from mrfi import EasyConfig, MRFI
from mrfi.error_mode import FloatFixedBitFlip
from simlingo_training.utils.custom_types import DrivingInput, LanguageLabel
from simlingo_training.utils.internvl2_utils import build_transform, dynamic_preprocess


SEED = 817
FIELDS = ("speed_waypoints", "route")
TARGET = "wp_encoder.mlp.0"
CONTEXTS = (
    (0.0, (10.0, 0.0)),
    (4.0, (10.0, 0.0)),
    (8.0, (20.0, 0.0)),
    (12.0, (20.0, 3.0)),
    (8.0, (10.0, -3.0)),
    (2.0, (5.0, 2.0)),
)
SPECIAL_TOKENS = (
    "<WAYPOINTS>", "<WAYPOINTS_DIFF>", "<ORG_WAYPOINTS_DIFF>", "<ORG_WAYPOINTS>",
    "<WAYPOINT_LAST>", "<ROUTE>", "<ROUTE_DIFF>", "<TARGET_POINT>",
)


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def configure_torch():
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # The upstream CUDA placeholder-mask cumsum has no strict deterministic
    # implementation. Test numerical repeatability on each input explicitly.
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    if hasattr(torch.backends, "mha"):
        torch.backends.mha.set_fastpath_enabled(False)
    seed_everything()


def dtype_counts(tensors):
    counts = Counter()
    for tensor in tensors:
        if torch.is_tensor(tensor):
            counts[str(tensor.dtype)] += tensor.numel()
    return dict(sorted(counts.items()))


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_inputs(base, image_path, tokenizer, count):
    config = AutoConfig.from_pretrained(str(base), trust_remote_code=True, local_files_only=True)
    spec = importlib.util.spec_from_file_location("offline_conversation", base / "conversation.py")
    conversation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conversation)
    with Image.open(image_path) as image:
        patches = dynamic_preprocess(image.convert("RGB"), image_size=448, use_thumbnail=False, max_num=2)
    transform = build_transform(input_size=448)
    pixels = torch.stack([transform(item) for item in patches]).float().unsqueeze(0).unsqueeze(0)
    image_size = config.force_image_size or config.vision_config.image_size
    tokens_per_patch = int((image_size // config.vision_config.patch_size) ** 2 * config.downsample_ratio ** 2)
    image_tokens = "<img>" + "<IMG_CONTEXT>" * (tokens_per_patch * len(patches)) + "</img>"
    cases = []
    for index, (speed, point) in enumerate(CONTEXTS[:count]):
        template = conversation.get_conv_template("internlm2-chat")
        text = f"<image>\nCurrent speed: {speed:.1f} m/s. Target waypoint: <TARGET_POINT><TARGET_POINT>. Follow the road."
        template.append_message(template.roles[0], text)
        template.append_message(template.roles[1], None)
        query = template.get_prompt()
        system_prefix = template.system_template.replace("{system_message}", template.system_message) + template.sep
        query = query.replace(system_prefix, "").replace("<image>", image_tokens, 1)
        ids = tokenizer([query], padding=True, return_tensors="pt", add_special_tokens=False)["input_ids"]
        cases.append({
            "id": f"context-{index}",
            "speed_mps": speed,
            "target_point": point,
            "next_target_point": (2 * point[0], 2 * point[1]),
            "text": query,
            "ids": ids,
        })
    return pixels, cases


def make_inputs(pixels, case, tokenizer, dtype):
    ids = case["ids"].to(device="cuda", copy=True)
    valid = ids != tokenizer.pad_token_id
    point_id = tokenizer.convert_tokens_to_ids("<TARGET_POINT>")
    points = np.array([case["target_point"], case["next_target_point"]], dtype=np.float32)
    label = LanguageLabel(ids, valid, valid, [{point_id: points}], [case["text"]], None)
    return DrivingInput(
        pixels.to(device="cuda", dtype=dtype, copy=True),
        None,
        torch.eye(3, device="cuda", dtype=torch.float32).unsqueeze(0),
        torch.eye(4, device="cuda", dtype=torch.float32).unsqueeze(0),
        torch.tensor([[case["speed_mps"]]], device="cuda", dtype=torch.float32),
        torch.tensor([case["target_point"]], device="cuda", dtype=torch.float32),
        label,
        label,
    )


def load_model(base, config_file, checkpoint_state, processor, dtype):
    cfg = OmegaConf.load(config_file)
    cfg.model.vision_model.variant = str(base)
    cfg.model.language_model.variant = str(base)
    cfg.model.vision_model.use_global_img = cfg.data_module.use_global_img
    load_pretrained = AutoModel.from_pretrained
    model_loads = []

    def load_local_eager(path, *args, **kwargs):
        if Path(path).resolve() != base:
            raise ValueError(f"Unexpected model path {path!r}. Only the local InternVL bundle is allowed.")
        kwargs.update(local_files_only=True, torch_dtype=dtype, attn_implementation="eager", use_flash_attn=False)
        model_loads.append(str(path))
        return load_pretrained(path, *args, **kwargs)

    old_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        # Both SimLingo adapters call AutoModel directly. The InternVL constructor
        # takes its own use_flash_attn flag for both vision and nested language.
        with patch.object(AutoModel, "from_pretrained", side_effect=load_local_eager):
            model = hydra.utils.instantiate(
                cfg.model, cfg_data_module=cfg.data_module, processor=processor, cache_dir=str(base),
                _recursive_=False,
            )
    finally:
        torch.set_default_dtype(old_dtype)
    if len(model_loads) != 2:
        raise RuntimeError(f"Expected both local adapters to load InternVL, saw {model_loads}")
    model.load_state_dict(checkpoint_state, strict=True)
    model = model.cuda().eval()
    floating_parameters = dtype_counts(p for p in model.parameters() if p.is_floating_point())
    allowed = {str(dtype), str(torch.float32)}
    if str(dtype) not in floating_parameters or set(floating_parameters) - allowed:
        raise RuntimeError(f"Unexpected parameter precision for {dtype}: {floating_parameters}")
    return model


def inspect_attention(model):
    internvl = model.vision_model.image_encoder.model
    vision_modules = [
        module for module in internvl.vision_model.modules()
        if type(module).__name__ == "InternAttention"
    ]
    language_modules = [
        module for name, module in model.language_model.named_modules()
        if name.endswith(".self_attn")
    ]
    language_classes = Counter(type(module).__name__ for module in language_modules)
    if not vision_modules or any(module.use_flash_attn for module in vision_modules):
        raise RuntimeError("The loaded vision attention is not the normal InternVL eager path.")
    language_config = model.language_model.model.config
    requested = getattr(language_config, "_attn_implementation", None)
    if requested != "eager" or not language_classes or any(
        "flash" in name.lower() or "sdpa" in name.lower() for name in language_classes
    ):
        raise RuntimeError(f"Unexpected language attention: {requested!r}, {dict(language_classes)}")
    if not model.predict_language:
        raise RuntimeError("Expected the released greedy language-conditioned path.")
    return {"vision_eager_modules": len(vision_modules), "language_attention_classes": dict(language_classes),
            "language_config": requested, "greedy_commentary": True}


def snapshot(output):
    speed_waypoints, route, language = output
    tensors = {}
    for name, tensor in zip(FIELDS, (speed_waypoints, route)):
        if not torch.is_tensor(tensor) or not bool(torch.isfinite(tensor).all()):
            raise RuntimeError(f"Invalid nominal output: {name}")
        tensors[name] = tensor.detach().cpu().clone()
    return {"tensors": tensors, "language": list(language) if isinstance(language, (tuple, list)) else language}


def bitwise_equal(first, second):
    return first.dtype == second.dtype and first.shape == second.shape and torch.equal(
        first.contiguous().reshape(-1).view(torch.uint8),
        second.contiguous().reshape(-1).view(torch.uint8),
    )


def equality(reference, result):
    return {
        "output_bitwise_equal": {
            name: bitwise_equal(reference["tensors"][name], result["tensors"][name]) for name in FIELDS
        },
        "language_exact_match": reference["language"] == result["language"],
    }


def equality_passed(result):
    return all(result["output_bitwise_equal"].values()) and result["language_exact_match"]


def run(model, pixels, case, tokenizer, dtype):
    inputs = make_inputs(pixels, case, tokenizer, dtype)
    with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
        return snapshot(model(inputs))


def audit_activation(wrapped, model, pixels, case, tokenizer, dtype, reference):
    target = dict(model.named_modules())[TARGET]
    if not isinstance(target, nn.Linear):
        raise TypeError(f"Expected an internal Linear at {TARGET}.")
    # The outer before-hook is installed before the MRFI hook by the caller.
    observations = target.precision_observations
    observations["active"] = True
    after = target.register_forward_hook(lambda _mod, _inputs, out: observations["after"].append(out.detach().clone()))
    try:
        run(wrapped, pixels, case, tokenizer, dtype)
    finally:
        observations["active"] = False
        after.remove()
    before_values, after_values = observations["before"], observations["after"]
    if len(before_values) != 1 or len(after_values) != 1:
        raise RuntimeError(f"Expected one internal invocation of {TARGET}, saw {len(before_values)}, {len(after_values)}")
    original, injected = before_values[0], after_values[0]
    if original.dtype != dtype:
        raise RuntimeError(f"Unexpected target activation dtype {original.dtype} in {dtype} run.")
    expected = original.clone()
    expected.view(-1)[0:1] = FloatFixedBitFlip(original.view(-1)[0:1].clone(), bit=0)
    bits_dtype = {torch.float32: torch.int32, torch.bfloat16: torch.int16}[dtype]
    changed = original.view(bits_dtype).flatten() ^ injected.view(bits_dtype).flatten()
    wrapped.global_FI_enabled = False
    recovery = equality(reference, run(wrapped, pixels, case, tokenizer, dtype))
    return {
        "module_fullname": TARGET, "dtype": str(original.dtype), "hit_count": len(before_values), "bit": 0,
        "matches_native_error_mode": bitwise_equal(expected, injected),
        "exactly_one_requested_bit_changed": int(torch.count_nonzero(changed).item()) == 1 and changed[0].item() == 1,
        "subsequent_disabled": recovery,
    }


def evaluate_dtype(model, pixels, cases, tokenizer, dtype, check_injection):
    outputs = {}
    repeats = {}
    controls = {}
    for case in cases:
        case_id = case["id"]
        outputs[case_id] = run(model, pixels, case, tokenizer, dtype)
        repeats[case_id] = equality(outputs[case_id], run(model, pixels, case, tokenizer, dtype))
        print("BARE", str(dtype), case_id, "repeat_bitwise", equality_passed(repeats[case_id]), flush=True)

    target = dict(model.named_modules())[TARGET]
    observations = {"active": False, "before": [], "after": []}

    def record_before(_module, _inputs, output):
        if observations["active"]:
            observations["before"].append(output.detach().clone())

    before = target.register_forward_hook(record_before)
    target.precision_observations = observations
    wrapped = None
    try:
        wrapped = MRFI(model, EasyConfig({"faultinject": [{
            "type": "activation_out",
            "module_fullname": TARGET,
            "selector": {"method": "FixPosition", "position": 0},
            "error_mode": {"method": "FloatFixedBitFlip", "bit": 0},
        }]}))
        for case in cases:
            case_id = case["id"]
            wrapped.global_FI_enabled = False
            disabled = equality(outputs[case_id], run(wrapped, pixels, case, tokenizer, dtype))
            wrapped.global_FI_enabled = True
            with wrapped.golden_run():
                golden = equality(outputs[case_id], run(wrapped, pixels, case, tokenizer, dtype))
            controls[case_id] = {"disabled": disabled, "golden": golden}
            print("CONTROL", str(dtype), case_id, equality_passed(disabled), equality_passed(golden), flush=True)
        injection = None
        if check_injection:
            first = cases[0]
            injection = audit_activation(wrapped, model, pixels, first, tokenizer, dtype, outputs[first["id"]])
        return outputs, repeats, controls, injection
    finally:
        if wrapped is not None:
            wrapped.close()
        before.remove()
        del target.precision_observations


def metrics(reference, result):
    first, second = reference.double(), result.double()
    if first.shape != second.shape:
        raise RuntimeError(f"Shape mismatch: {first.shape} versus {second.shape}")
    difference = second - first
    norm = first.norm().item()
    return {
        "shape": list(first.shape),
        "fp32_output_dtype": str(reference.dtype),
        "bf16_output_dtype": str(result.dtype),
        "max_abs": difference.abs().max().item(),
        "mae": difference.abs().mean().item(),
        "rmse": difference.square().mean().sqrt().item(),
        "relative_l2": difference.norm().item() / norm if norm > 0 else None,
        "numerically_exact": bool(torch.equal(first, second)),
    }


def output_values(snapshot_value):
    return {name: tensor.double().tolist() for name, tensor in snapshot_value["tensors"].items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "carla-fi")
    parser.add_argument("--image", type=Path, help="Local CARLA screenshot, defaults to the installed smoke image")
    parser.add_argument("--cases", type=int, choices=range(1, len(CONTEXTS) + 1), default=4)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-injection", action="store_true", help="Inspect one internal bit flip per dtype")
    args = parser.parse_args()
    root = args.root.resolve()
    base = (root / "models/InternVL2-1B").resolve()
    model_path = root / "models/simlingo/simlingo"
    checkpoint = model_path / "checkpoints/epoch=013.ckpt/pytorch_model.pt"
    image = (args.image or root / "experiments/carla-smoke-rgb.png").resolve()
    configure_torch()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The offline SimLingo environment requires CUDA with BF16 support.")
    if mrfi.__version__ != "2.1.0+bf16.1":
        raise RuntimeError(f"Expected the installed native-BF16 MRFI, found {mrfi.__version__}.")

    processor = AutoProcessor.from_pretrained(str(base), trust_remote_code=True, local_files_only=True)
    tokenizer = getattr(processor, "tokenizer", processor)
    tokenizer.add_special_tokens({"additional_special_tokens": list(SPECIAL_TOKENS)})
    tokenizer.padding_side = "left"
    pixels, cases = prepare_inputs(base, image, tokenizer, args.cases)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    checkpoint_dtypes = dtype_counts(state.values())
    variants = {}
    for key, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        seed_everything()
        model = load_model(base, model_path / ".hydra/config.yaml", state, processor, dtype)
        attention = inspect_attention(model)
        parameters = dtype_counts(model.parameters())
        buffers = dtype_counts(model.buffers())
        print("LOADED", key, parameters, buffers, attention, flush=True)
        outputs, repeats, controls, injection = evaluate_dtype(
            model, pixels, cases, tokenizer, dtype, args.check_injection,
        )
        variants[key] = {
            "parameter_dtype_element_counts": parameters, "buffer_dtype_element_counts": buffers,
            "attention": attention, "outputs": outputs, "bare_repeat": repeats, "mrfi_controls": controls,
            "activation_check": injection,
        }
        del model
        gc.collect()
        torch.cuda.empty_cache()
    if variants["fp32"]["attention"] != variants["bf16"]["attention"]:
        raise RuntimeError("FP32 and BF16 resolved to different attention implementations.")
    del state

    fp32 = variants["fp32"].pop("outputs")
    bf16 = variants["bf16"].pop("outputs")
    samples = []
    language_matches = []
    for case in cases:
        case_id = case["id"]
        first, second = fp32[case_id], bf16[case_id]
        language_match = None
        if isinstance(first["language"], list) and isinstance(second["language"], list):
            if first["language"] and second["language"]:
                language_match = first["language"] == second["language"]
                language_matches.append(language_match)
        samples.append({
            "id": case_id, "speed_mps": case["speed_mps"],
            "target_point": case["target_point"], "next_target_point": case["next_target_point"],
            "outputs": {"fp32": output_values(first), "bf16": output_values(second)},
            "metrics": {name: metrics(first["tensors"][name], second["tensors"][name]) for name in FIELDS},
            "decoded_language": {"fp32": first["language"], "bf16": second["language"]},
            "decoded_language_exact_match": language_match,
        })
    summary = {
        "model": "SimLingo / local InternVL2-1B",
        "scope": "Offline numeric comparison, one CARLA RGB frame with varied speed and navigation context.",
        "checkpoint": str(checkpoint), "checkpoint_sha256": file_sha256(checkpoint),
        "checkpoint_dtype_element_counts": checkpoint_dtypes,
        "image": str(image), "image_sha256": file_sha256(image),
        "matching": {
            "seed": SEED, "attention": "eager both ways; dtype-specific arithmetic kernels can differ",
            "autocast": False, "tf32": False, "deterministic_algorithms": "warn_only",
            "determinism_limitation": "Upstream CUDA placeholder-mask cumsum has no strict deterministic implementation. "
                                      "The script checks bare-forward bitwise repeatability on every input in both dtypes.",
            "input_dtypes": {"image_preprocess": "float32", "image_at_model": "variant dtype",
                             "ego_speed_and_target": "float32", "token_ids": "int64", "token_masks": "bool"},
            "commentary": "model-native greedy decoding; different decoded text can condition different paths",
            "interpretation": "The FP32 run promotes checkpoint values for inference; it is not an FP32 training baseline.",
        },
        "software": {"torch": torch.__version__, "mrfi": mrfi.__version__, "cuda": torch.version.cuda},
        "gpu": torch.cuda.get_device_name(0), "variants": variants, "samples": samples,
        "aggregate": {
            name: metrics(torch.cat([fp32[c["id"]]["tensors"][name] for c in cases]),
                          torch.cat([bf16[c["id"]]["tensors"][name] for c in cases]))
            for name in FIELDS
        },
        "decoded_language_exact_match": {
            "matching": sum(language_matches), "compared": len(language_matches),
            "rate": sum(language_matches) / len(language_matches) if language_matches else None,
        },
    }
    repeats_pass = all(
        equality_passed(repeat) for mode in variants.values() for repeat in mode["bare_repeat"].values()
    )
    controls_pass = all(
        equality_passed(record)
        for mode in variants.values() for case in mode["mrfi_controls"].values() for record in case.values()
    )
    injections_pass = all(
        result is None or (result["matches_native_error_mode"] and result["exactly_one_requested_bit_changed"]
                           and equality_passed(result["subsequent_disabled"]))
        for result in (mode["activation_check"] for mode in variants.values())
    )
    summary["bare_repeats_passed"] = repeats_pass
    summary["mrfi_controls_passed"] = controls_pass
    summary["activation_checks_passed"] = injections_pass if args.check_injection else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("RESULT", args.output, json.dumps(summary["aggregate"]), flush=True)
    return 0 if repeats_pass and controls_pass and injections_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
