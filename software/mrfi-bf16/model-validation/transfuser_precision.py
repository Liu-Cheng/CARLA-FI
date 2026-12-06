"""Offline numerical comparison, not a driving-performance evaluation."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import contextlib
import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import jsonpickle
import numpy as np
from PIL import Image
import torch
from torch import nn
from config import GlobalConfig
from model import LidarCenterNet
from mrfi import EasyConfig, MRFI


def tensors(value, prefix="out"):
    if torch.is_tensor(value):
        yield prefix, value
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            yield from tensors(item, prefix + "." + str(index))
    elif isinstance(value, dict):
        for key, item in sorted(value.items()):
            yield from tensors(item, prefix + "." + str(key))


def snapshot(value):
    return {key: item.detach().cpu().clone() for key, item in tensors(value)}


def raw_equal(left, right):
    if left.dtype != right.dtype or left.shape != right.shape:
        return False
    return torch.equal(left.contiguous().reshape(-1).view(torch.uint8),
                       right.contiguous().reshape(-1).view(torch.uint8))


def identical(reference, actual):
    a, b = reference, snapshot(actual)
    same_keys = a.keys() == b.keys()
    mismatch = [key for key in a if key not in b or not raw_equal(a[key], b[key])]
    return {"bitwise_equal": same_keys and not mismatch, "mismatches": mismatch}


def metrics(reference, actual):
    a, b = reference.double(), actual.double()
    delta = b - a
    return {
        "shape": list(a.shape), "reference_dtype": str(reference.dtype),
        "comparison_dtype": str(actual.dtype),
        "finite": bool(torch.isfinite(a).all() and torch.isfinite(b).all()),
        "max_abs": delta.abs().max().item(),
        "mae": delta.abs().mean().item(),
        "rmse": delta.square().mean().sqrt().item(),
        "relative_l2": (delta.norm() / a.norm().clamp_min(1e-12)).item(),
        "numerically_exact": bool(torch.equal(a, b)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path.home() / "carla-fi"))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    checkpoint = root / "models/transfuser/pretrained_models/all_towns/model_0030_0.pth"
    config_file = checkpoint.parent / "config.json"
    image_file = root / "experiments/carla-smoke-rgb.png"
    torch.manual_seed(817)
    np.random.seed(817)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # CUDA cumsum in the unmodified position encoder has no strict deterministic
    # implementation. Keep the shared backend policy and audit bare-model repeats.
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)

    config = GlobalConfig()
    config.__dict__.update(jsonpickle.decode(config_file.read_text()).__dict__)
    net = LidarCenterNet(config)
    if config.sync_batch_norm:
        net = nn.SyncBatchNorm.convert_sync_batchnorm(net)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    checkpoint_dtypes = {}
    for item in state.values():
        if torch.is_tensor(item):
            checkpoint_dtypes[str(item.dtype)] = checkpoint_dtypes.get(str(item.dtype), 0) + item.numel()
    net.load_state_dict(state, strict=True)
    del state
    net = net.cuda().eval()
    speed_layers = [(name, mod) for name, mod in net.named_modules()
                    if "target_speed_network" in name and isinstance(mod, nn.Linear)]
    assert speed_layers, "No target-speed Linear module found"
    selected_name, selected_layer = speed_layers[-1]
    print("LOADED", str(checkpoint), "target", selected_name, flush=True)

    h = config.cropped_height if config.crop_image else config.camera_height
    w = config.cropped_width if config.crop_image else config.camera_width
    pixels = np.array(Image.open(image_file).convert("RGB").resize((w, h)))
    rgb = torch.from_numpy(pixels.copy()).permute(2, 0, 1).unsqueeze(0).float().cuda()
    channels = config.lidar_seq_len * (2 if config.use_ground_plane else 1)
    lidar_shape = (1, channels, config.lidar_resolution_height, config.lidar_resolution_width)
    rng = np.random.RandomState(817)
    synthetic = np.zeros(lidar_shape, np.float32)
    for _ in range(400):
        row, col = rng.randint(0, lidar_shape[-2]), rng.randint(0, lidar_shape[-1])
        synthetic[0, :, row, col] = rng.randint(1, config.hist_max_per_pixel + 1) / config.hist_max_per_pixel
    lidars = {
        "zero": torch.zeros(lidar_shape, device="cuda"),
        "synthetic_nonzero": torch.from_numpy(synthetic).cuda(),
    }
    contexts = [(0., (10., 0.)), (4., (10., 0.)), (8., (20., 0.)),
                (12., (20., 3.)), (8., (10., -3.)), (2., (5., 2.))]
    cases = []
    for lidar_name, lidar in lidars.items():
        for index, (speed, point) in enumerate(contexts):
            cases.append({
                "id": lidar_name + "-" + str(index),
                "lidar_kind": lidar_name, "speed_mps": speed, "target_point": list(point),
                "inputs": (rgb, lidar, torch.tensor([point], device="cuda"),
                           torch.tensor([[speed]], device="cuda"),
                           torch.tensor([[0., 0., 0., 1., 0., 0.]], device="cuda")),
            })

    observed = []
    stage = {"name": "plain", "capture": False}
    def before_hook(module, inputs, output):
        if stage["capture"]:
            observed.append({"stage": stage["name"], "side": "before", "value": output.detach().clone()})
    before_handle = selected_layer.register_forward_hook(before_hook)
    def execute(model, case, mode):
        inputs = tuple(item.clone() for item in case["inputs"])
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(mode == "bf16_amp")):
            result = model(*inputs, target_point_next=inputs[2])
        torch.cuda.synchronize()
        return result

    reference = {}
    rows = []
    for case in cases:
        ref = execute(net, case, "fp32")
        low = execute(net, case, "bf16_amp")
        ref_snap, low_snap = snapshot(ref), snapshot(low)
        repeat_ref = identical(ref_snap, execute(net, case, "fp32"))
        repeat_low = identical(low_snap, execute(net, case, "bf16_amp"))
        assert repeat_ref["bitwise_equal"] and repeat_low["bitwise_equal"], "Bare-model repeat changed"
        for value in list(ref_snap.values()) + list(low_snap.values()):
            assert torch.isfinite(value).all(), "Nonfinite clean output"
        reference[case["id"]] = {"fp32": ref_snap, "bf16_amp": low_snap}
        ref_prob = torch.softmax(ref_snap["out.1"].float(), dim=-1)
        low_prob = torch.softmax(low_snap["out.1"].float(), dim=-1)
        distance = (low_snap["out.2"].float() - ref_snap["out.2"].float()).norm(dim=-1)
        row = {key: value for key, value in case.items() if key != "inputs"}
        row.update({
            "bare_repeat": {"fp32": repeat_ref, "bf16_amp": repeat_low},
            "outputs": {key: metrics(ref_snap[key], low_snap[key]) for key in ref_snap},
            "checkpoints_mean_displacement_m": distance.mean().item(),
            "checkpoints_max_displacement_m": distance.max().item(),
            "checkpoints_final_displacement_m": distance[:, -1].mean().item(),
            "speed_top1_fp32": int(ref_prob.argmax()),
            "speed_top1_bf16": int(low_prob.argmax()),
            "speed_prob_max_abs": (low_prob - ref_prob).abs().max().item(),
            "speed_prob_total_variation": ((low_prob - ref_prob).abs().sum() / 2).item(),
            "brake_probability_threshold": float(config.brake_uncertainty_threshold),
            "brake_gate_fp32": bool(ref_prob[0, 0] > config.brake_uncertainty_threshold),
            "brake_gate_bf16": bool(low_prob[0, 0] > config.brake_uncertainty_threshold),
            "reference_predictions": {"logits": ref_snap["out.1"].float().tolist(), "checkpoints": ref_snap["out.2"].float().tolist()},
            "bf16_predictions": {"logits": low_snap["out.1"].float().tolist(), "checkpoints": low_snap["out.2"].float().tolist()},
        })
        rows.append(row)
        print("BASELINE", row["id"], row["checkpoints_max_displacement_m"],
              row["speed_top1_fp32"], row["speed_top1_bf16"], flush=True)
    fi_config = EasyConfig({"faultinject": [{
        "type": "activation_out", "enabled": True, "module_fullname": selected_name,
        "selector": {"method": "FixPosition", "position": 0},
        "error_mode": {"method": "FloatFixedBitFlip", "bit": 15},
    }]})
    # MRFI forwards eval() to the underlying nn.Module and returns that module.
    # Keep the wrapper reference so its fault controls remain effective.
    wrapped = MRFI(net, fi_config)
    wrapped.eval()
    def after_hook(module, inputs, output):
        if stage["capture"]:
            observed.append({"stage": stage["name"], "side": "after", "value": output.detach().clone()})
    after_handle = selected_layer.register_forward_hook(after_hook)
    transparency = []
    for case in cases:
        for mode in ("fp32", "bf16_amp"):
            expected = reference[case["id"]][mode]
            wrapped.global_FI_enabled = False
            disabled = identical(expected, execute(wrapped, case, mode))
            wrapped.global_FI_enabled = True
            with wrapped.golden_run():
                golden = identical(expected, execute(wrapped, case, mode))
            transparency.append({"case": case["id"], "mode": mode, "disabled": disabled, "golden": golden})
            assert disabled["bitwise_equal"] and golden["bitwise_equal"], transparency[-1]

    stage.update(name="injected", capture=True)
    observed.clear()
    injected_result = execute(wrapped, cases[0], "bf16_amp")
    stage["capture"] = False
    pre = [entry["value"] for entry in observed if entry["side"] == "before"]
    post = [entry["value"] for entry in observed if entry["side"] == "after"]
    assert len(pre) == len(post) == 1, "Expected one target invocation"
    assert pre[0].dtype == post[0].dtype == torch.bfloat16
    delta = (pre[0].view(torch.int16).flatten() ^ post[0].view(torch.int16).flatten()).cpu()
    assert delta[0] == -32768 and torch.count_nonzero(delta) == 1
    wrapped.global_FI_enabled = False
    restored = identical(reference[cases[0]["id"]]["bf16_amp"], execute(wrapped, cases[0], "bf16_amp"))
    assert restored["bitwise_equal"], restored
    before_handle.remove()
    after_handle.remove()
    report = {
        "model": "TransFuser++ single checkpoint, all_towns/model_0030_0.pth",
        "scope": "Offline numerical comparison on one real CARLA RGB image, six constructed driving contexts, and zero/synthetic LiDAR. Not an ensemble or driving-performance measurement.",
        "precision": {"reference": "FP32 weights and inputs, autocast disabled, TF32 disabled",
                      "comparison": "Same FP32 weights and inputs under CUDA BF16 autocast; FP32 operations retained as chosen by PyTorch"},
        "checkpoint_source_dtypes": checkpoint_dtypes,
        "environment": {"python": os.sys.version, "torch": torch.__version__, "mrfi": importlib.metadata.version("MRFI"), "gpu": torch.cuda.get_device_name(0)},
        "image_sha256": hashlib.sha256(image_file.read_bytes()).hexdigest(),
        "backend_policy": "deterministic algorithms with warn_only for unsupported CUDA cumsum, MHA fastpath disabled, SDPA math only, TF32 disabled; bare-model repeats audited",
        "case_count": len(cases), "cases": rows, "wrapper_transparency": transparency,
        "fault_smoke": {"module": selected_name, "dtype": str(pre[0].dtype), "target_invocations": 1,
                        "element": 0, "bit": 15, "changed_elements": 1, "raw_xor_mask": "0x8000",
                        "before": pre[0].float().cpu().tolist(), "after": post[0].float().cpu().tolist(),
                        "next_disabled_run": restored},
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print("REPORT", path, flush=True)


if __name__ == "__main__":
    main()
