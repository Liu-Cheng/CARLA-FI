"""Recompute positional agreement from the archived prediction arrays."""
import json
import math
from pathlib import Path


def positional_metrics(reference, comparison):
    distances = []
    differences = []
    squared_reference = []
    for first, second in zip(reference, comparison):
        assert len(first) == len(second) == 2
        delta = [b - a for a, b in zip(first, second)]
        distances.append(math.sqrt(sum(x * x for x in delta)))
        differences.extend(delta)
        squared_reference.extend(x * x for x in first)
    return {
        "points": len(distances),
        "mean_displacement_m": sum(distances) / len(distances),
        "max_displacement_m": max(distances),
        "coordinate_mae_m": sum(abs(x) for x in differences) / len(differences),
        "coordinate_rmse_m": math.sqrt(sum(x * x for x in differences) / len(differences)),
        "relative_l2": math.sqrt(sum(x * x for x in differences) / sum(squared_reference)),
    }


def main():
    root = Path(__file__).resolve().parent
    sim = json.loads((root / "simlingo-results.json").read_text())
    tf = json.loads((root / "transfuser-results.json").read_text())
    sim_positions = {}
    for field in ("route", "speed_waypoints"):
        variants = {
            mode: [point for case in sim["samples"]
                   for batch in case["outputs"][mode][field] for point in batch]
            for mode in ("fp32", "bf16")
        }
        sim_positions[field] = positional_metrics(variants["fp32"], variants["bf16"])
    tf_positions = {
        key: [point for case in tf["cases"] for batch in case[key]["checkpoints"] for point in batch]
        for key in ("reference_predictions", "bf16_predictions")
    }
    tf_controls = sum(int(entry[key]["bitwise_equal"]) for entry in tf["wrapper_transparency"]
                      for key in ("disabled", "golden"))
    sim_controls = sum(int(all(entry["output_bitwise_equal"].values()) and entry["language_exact_match"])
                       for variant in sim["variants"].values()
                       for case in variant["mrfi_controls"].values() for entry in case.values())
    summary = {
        "test_date": "2026-12-06",
        "scope": "One shared real CARLA image with constructed navigation/ego-state inputs. Offline agreement only.",
        "simlingo": {
            "case_count": len(sim["samples"]), "positions": sim_positions,
            "language_match": sim["decoded_language_exact_match"],
            "wrapper_controls_passed": sim_controls, "wrapper_controls_total": 16,
            "bare_repeats_passed": sim["bare_repeats_passed"],
            "activation_checks_passed": sim["activation_checks_passed"],
        },
        "transfuser": {
            "case_count": len(tf["cases"]),
            "checkpoints": positional_metrics(tf_positions["reference_predictions"], tf_positions["bf16_predictions"]),
            "speed_top1_matches": sum(x["speed_top1_fp32"] == x["speed_top1_bf16"] for x in tf["cases"]),
            "brake_gate_matches": sum(x["brake_gate_fp32"] == x["brake_gate_bf16"] for x in tf["cases"]),
            "speed_probability_max_abs": max(x["speed_prob_max_abs"] for x in tf["cases"]),
            "wrapper_controls_passed": tf_controls, "wrapper_controls_total": 48,
            "bare_repeats_passed": all(x["bare_repeat"][mode]["bitwise_equal"]
                                       for x in tf["cases"] for mode in ("fp32", "bf16_amp")),
            "activation_check_passed": tf["fault_smoke"]["changed_elements"] == 1
                                       and tf["fault_smoke"]["raw_xor_mask"] == "0x8000"
                                       and tf["fault_smoke"]["next_disabled_run"]["bitwise_equal"],
        },
    }
    assert sim["mrfi_controls_passed"] and sim_controls == 16 and tf_controls == 48
    assert sim["bare_repeats_passed"] and sim["activation_checks_passed"]
    assert summary["transfuser"]["bare_repeats_passed"] and summary["transfuser"]["activation_check_passed"]
    assert sim["image_sha256"] == tf["image_sha256"]
    text = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    (root / "summary.json").write_bytes(text.encode("utf-8"))
    print(text)


if __name__ == "__main__":
    main()
