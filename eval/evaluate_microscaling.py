#!/usr/bin/env python3
"""Evaluate microscaling reproduction artifacts.

This file intentionally imports nothing from method/. It reads the JSON artifact
written by any candidate implementation and computes the benchmark scores.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


KNOWN_SCALE_FORMATS = {
    "ue4m3": {
        "scale_bits": 8.0,
        "scale_mantissa_bits": 3.0,
        "requires_global_scale": 0.0,
    },
    "ue5m3": {
        "scale_bits": 8.0,
        "scale_mantissa_bits": 3.0,
        "requires_global_scale": 0.0,
    },
}


def _nearest_sigma_key(sweep: dict, sigma: float) -> str:
    return min(sweep.keys(), key=lambda k: abs(float(k) - sigma))


def _normal_methods(sweep: dict) -> list[str]:
    methods: set[str] = set()
    for by_method in sweep.values():
        methods.update(by_method.keys())
    return sorted(methods)


def _mean(values: list[float]) -> float:
    if not values:
        raise ValueError("cannot average an empty list")
    return sum(values) / len(values)


def evaluate(artifact: Path) -> dict:
    data = json.loads(artifact.read_text())
    sweep = data["normal_sweep"]
    narrow_key = _nearest_sigma_key(sweep, 0.01)
    sorted_sigmas = sorted(sweep.keys(), key=float)

    scores = {
        "experiments": {
            "normal_mse_crossover": {"results": {}},
            "ideal_distribution_robustness": {"results": {}},
            "theory_decomposition_alignment": {"results": {}},
            "scale_range_mitigation": {"results": {}},
        }
    }

    for method in _normal_methods(sweep):
        inverted_sigmas = []
        for key in sorted_sigmas:
            if method not in sweep[key]:
                continue
            bs8 = float(sweep[key][method]["8"]["mse"])
            bs16 = float(sweep[key][method]["16"]["mse"])
            if bs8 > bs16:
                inverted_sigmas.append(float(key))
        crossover_sigma = max(inverted_sigmas) if inverted_sigmas else 0.0
        by_bs = sweep[narrow_key][method]
        mse8 = float(by_bs["8"]["mse"])
        mse16 = float(by_bs["16"]["mse"])
        mse32 = float(by_bs["32"]["mse"])
        bf16 = sweep[narrow_key]["bf16_scales"]
        bf16_mse8 = float(bf16["8"]["mse"])
        bf16_mse16 = float(bf16["16"]["mse"])
        inv = data["per_block_inversion"][method]
        scores["experiments"]["normal_mse_crossover"]["results"][method] = {
            "crossover_sigma_8_vs_16": crossover_sigma,
            "mse_ratio_bs8_over_bs16": mse8 / mse16,
            "mse8_over_bf16_scales": mse8 / bf16_mse8,
            "mse16_over_bf16_scales": mse16 / bf16_mse16,
            "fraction_parent_blocks_inverted": float(inv["fraction_bs8_worse_than_bs16"]),
            "monotonicity_violations": float((mse8 > mse16) + (mse16 > mse32)),
            "inversion_present": float(mse8 > mse16),
        }

    robustness = data.get("ideal_distribution_robustness", {})
    if robustness:
        robustness_methods: set[str] = set()
        for dist_result in robustness.values():
            robustness_methods.update(dist_result["methods"].keys())
        for method in sorted(robustness_methods):
            ratios = []
            inversions = []
            mse8_over_ue4m3 = []
            mse8_over_bf16_scales = []
            mse16_over_bf16_scales = []
            for dist_result in robustness.values():
                if method not in dist_result["methods"]:
                    continue
                method_result = dist_result["methods"][method]
                ue4_mse8 = float(dist_result["methods"]["ue4m3"]["mse_bs8"])
                bf16_result = dist_result["methods"]["bf16_scales"]
                bf16_mse8 = float(bf16_result["mse_bs8"])
                bf16_mse16 = float(bf16_result["mse_bs16"])
                ratios.append(float(method_result["mse_ratio_bs8_over_bs16"]))
                inversions.append(float(method_result["inversion_present"]))
                mse8_over_ue4m3.append(float(method_result["mse_bs8"]) / ue4_mse8)
                mse8_over_bf16_scales.append(float(method_result["mse_bs8"]) / bf16_mse8)
                mse16_over_bf16_scales.append(float(method_result["mse_bs16"]) / bf16_mse16)
            scores["experiments"]["ideal_distribution_robustness"]["results"][method] = {
                "distributions_tested": float(len(ratios)),
                "inversion_rate": _mean(inversions),
                "mean_mse_ratio_bs8_over_bs16": _mean(ratios),
                "mean_mse8_over_ue4m3": _mean(mse8_over_ue4m3),
                "mean_mse8_over_bf16_scales": _mean(mse8_over_bf16_scales),
                "mean_mse16_over_bf16_scales": _mean(mse16_over_bf16_scales),
            }

    theory = data.get("theory_decomposition", {})
    if theory:
        relative_errors = []
        zero_shares = []
        xmax_share_gaps = []
        total_ratios = []
        for sigma_key, by_block in theory.items():
            for item in by_block.values():
                relative_errors.append(float(item["theory_to_simulation_relative_error"]))
                zero_shares.append(float(item["share_zero_scale"]))
            if "8" in by_block and "16" in by_block:
                bs8 = by_block["8"]
                bs16 = by_block["16"]
                xmax_share_gaps.append(float(bs8["share_xmax"]) - float(bs16["share_xmax"]))
                total_ratios.append(float(bs8["mse_theory"]) / float(bs16["mse_theory"]))
        scores["experiments"]["theory_decomposition_alignment"]["results"]["ue4m3_theory"] = {
            "settings_tested": float(sum(len(v) for v in theory.values())),
            "mean_theory_to_simulation_relative_error": sum(relative_errors) / len(relative_errors),
            "max_zero_scale_share": max(zero_shares),
            "mean_xmax_share_gap_bs8_minus_bs16": sum(xmax_share_gaps) / len(xmax_share_gaps),
            "mean_theory_mse_ratio_bs8_over_bs16": sum(total_ratios) / len(total_ratios),
        }

    primary_sigma = float(narrow_key)
    min_nonzero = data["metadata"].get("scale_min_nonzero", {})
    scale_formats = data["metadata"].get("scale_formats", {})
    scale_methods = set(min_nonzero) | set(scale_formats)
    for method in _normal_methods(sweep):
        if method.endswith("_s") and method[:-2] in min_nonzero:
            scale_methods.add(method)

    for method in sorted(scale_methods):
        base = method[:-2] if method.endswith("_s") else method
        format_info = scale_formats.get(base, {})
        known_info = KNOWN_SCALE_FORMATS.get(base)
        if known_info is None and not format_info:
            raise KeyError(
                f"metadata.scale_formats must describe unknown scale format {base!r}"
            )
        if base in min_nonzero:
            min_scale = float(min_nonzero[base])
        elif "min_nonzero_scale" in format_info:
            min_scale = float(format_info["min_nonzero_scale"])
        else:
            raise KeyError(f"metadata lacks min_nonzero_scale for {base!r}")

        if "scale_bits" in format_info:
            scale_bits = float(format_info["scale_bits"])
        elif known_info is not None:
            scale_bits = known_info["scale_bits"]
        else:
            raise KeyError(f"metadata.scale_formats[{base!r}] lacks scale_bits")

        fallback_mantissa = (
            known_info["scale_mantissa_bits"] if known_info is not None else None
        )
        mantissa_value = format_info.get(
            "scale_mantissa_bits",
            format_info.get("mantissa_bits", fallback_mantissa),
        )
        if mantissa_value is None:
            raise KeyError(f"metadata.scale_formats[{base!r}] lacks scale_mantissa_bits")
        mantissa_bits = float(mantissa_value)

        default_global_scale = known_info["requires_global_scale"] if known_info else 0.0
        requires_global_scale = float(
            format_info.get(
                "requires_global_scale",
                format_info.get("per_tensor_scale", default_global_scale),
            )
        )
        if method.endswith("_s"):
            requires_global_scale = 1.0

        scores["experiments"]["scale_range_mitigation"]["results"][method] = {
            "min_nonzero_scale": min_scale,
            "scale_floor_over_primary_sigma": min_scale / primary_sigma,
            "scale_bits": scale_bits,
            "scale_mantissa_bits": mantissa_bits,
            "requires_global_scale": requires_global_scale,
        }
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", default="outputs/microscaling_results.json")
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()

    scores = evaluate(Path(args.artifact))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2, sort_keys=True))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
