#!/usr/bin/env python3
"""Visible train-slice evaluator for microscaling artifacts.

This evaluator is intentionally method-agnostic: it reads the JSON artifact
emitted by a candidate method and computes scores from a visible subset of the
synthetic evaluation settings. It imports nothing from method/ or eval/test/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


SLICE = "train"
NORMAL_SIGMAS = (0.005, 0.015, 0.03)
PRIMARY_NORMAL_SIGMA = 0.015
ROBUSTNESS_DISTRIBUTIONS = ("uniform", "student_t_df3")
THEORY_SIGMAS = (0.005, 0.02)


def _nearest_key(mapping: dict, value: float) -> str:
    return min(mapping.keys(), key=lambda key: abs(float(key) - value))


def _selected_keys(mapping: dict, targets: tuple[float, ...]) -> list[str]:
    keys: list[str] = []
    for target in targets:
        key = _nearest_key(mapping, target)
        if key not in keys:
            keys.append(key)
    return sorted(keys, key=float)


def _mean(values: list[float]) -> float:
    if not values:
        raise ValueError("cannot average an empty list")
    return sum(values) / len(values)


def _normal_methods(sweep: dict, keys: list[str]) -> list[str]:
    methods: set[str] = set()
    for key in keys:
        methods.update(sweep[key].keys())
    return sorted(methods)


def _score_normal(data: dict) -> dict:
    sweep = data["normal_sweep"]
    keys = _selected_keys(sweep, NORMAL_SIGMAS)
    primary_key = _nearest_key(sweep, PRIMARY_NORMAL_SIGMA)
    sorted_keys = sorted(keys, key=float)

    results: dict = {}
    for method in _normal_methods(sweep, sorted_keys):
        inverted_sigmas = []
        for key in sorted_keys:
            by_block = sweep[key].get(method)
            if by_block is None:
                raise KeyError(f"normal_sweep[{key!r}] lacks method {method!r}")
            bs8 = float(by_block["8"]["mse"])
            bs16 = float(by_block["16"]["mse"])
            if bs8 > bs16:
                inverted_sigmas.append(float(key))

        primary = sweep[primary_key][method]
        mse8 = float(primary["8"]["mse"])
        mse16 = float(primary["16"]["mse"])
        mse32 = float(primary["32"]["mse"])
        inversion = data["per_block_inversion"][method]
        results[method] = {
            "crossover_sigma_8_vs_16": max(inverted_sigmas) if inverted_sigmas else 0.0,
            "mse_ratio_bs8_over_bs16": mse8 / mse16,
            "fraction_parent_blocks_inverted": float(inversion["fraction_bs8_worse_than_bs16"]),
            "monotonicity_violations": float((mse8 > mse16) + (mse16 > mse32)),
            "inversion_present": float(mse8 > mse16),
        }
    return results


def _score_robustness(data: dict) -> dict:
    robustness = data.get("ideal_distribution_robustness", {})
    if not robustness:
        return {}

    selected = [name for name in ROBUSTNESS_DISTRIBUTIONS if name in robustness]
    if len(selected) != len(ROBUSTNESS_DISTRIBUTIONS):
        missing = sorted(set(ROBUSTNESS_DISTRIBUTIONS) - set(selected))
        raise KeyError(f"artifact lacks train robustness distributions: {missing}")

    methods: set[str] = set()
    for name in selected:
        methods.update(robustness[name]["methods"].keys())

    results: dict = {}
    for method in sorted(methods):
        ratios: list[float] = []
        inversions: list[float] = []
        mse8_over_ue4m3: list[float] = []
        for name in selected:
            dist_result = robustness[name]
            if method not in dist_result["methods"]:
                raise KeyError(f"robustness distribution {name!r} lacks method {method!r}")
            method_result = dist_result["methods"][method]
            ue4_mse8 = float(dist_result["methods"]["ue4m3"]["mse_bs8"])
            ratios.append(float(method_result["mse_ratio_bs8_over_bs16"]))
            inversions.append(float(method_result["inversion_present"]))
            mse8_over_ue4m3.append(float(method_result["mse_bs8"]) / ue4_mse8)
        results[method] = {
            "distributions_tested": float(len(selected)),
            "inversion_rate": _mean(inversions),
            "mean_mse_ratio_bs8_over_bs16": _mean(ratios),
            "mean_mse8_over_ue4m3": _mean(mse8_over_ue4m3),
        }
    return results


def _score_theory(data: dict) -> dict:
    theory = data.get("theory_decomposition", {})
    if not theory:
        return {}

    keys = _selected_keys(theory, THEORY_SIGMAS)
    relative_errors: list[float] = []
    zero_shares: list[float] = []
    xmax_share_gaps: list[float] = []
    total_ratios: list[float] = []

    for key in keys:
        by_block = theory[key]
        for item in by_block.values():
            relative_errors.append(float(item["theory_to_simulation_relative_error"]))
            zero_shares.append(float(item["share_zero_scale"]))
        if "8" in by_block and "16" in by_block:
            bs8 = by_block["8"]
            bs16 = by_block["16"]
            xmax_share_gaps.append(float(bs8["share_xmax"]) - float(bs16["share_xmax"]))
            total_ratios.append(float(bs8["mse_theory"]) / float(bs16["mse_theory"]))

    return {
        "ue4m3_theory": {
            "settings_tested": float(sum(len(theory[key]) for key in keys)),
            "mean_theory_to_simulation_relative_error": _mean(relative_errors),
            "max_zero_scale_share": max(zero_shares),
            "mean_xmax_share_gap_bs8_minus_bs16": _mean(xmax_share_gaps),
            "mean_theory_mse_ratio_bs8_over_bs16": _mean(total_ratios),
        }
    }


def _score_scale_range(data: dict) -> dict:
    metadata = data["metadata"]
    min_nonzero = metadata["scale_min_nonzero"]
    normal_methods = _normal_methods(data["normal_sweep"], list(data["normal_sweep"].keys()))

    methods = set(min_nonzero)
    for method in normal_methods:
        if method.endswith("_s") and method[:-2] in min_nonzero:
            methods.add(method)

    results: dict = {}
    for method in sorted(methods):
        base = method[:-2] if method.endswith("_s") else method
        results[method] = {
            "min_nonzero_scale": float(min_nonzero[base]),
            "scale_bits": 8.0,
            "scale_mantissa_bits": 3.0,
            "requires_global_scale": float(method.endswith("_s")),
        }
    return results


def evaluate(artifact: Path) -> dict:
    data = json.loads(artifact.read_text())
    return {
        "_metadata": {
            "slice": SLICE,
            "normal_sigmas": list(NORMAL_SIGMAS),
            "primary_normal_sigma": PRIMARY_NORMAL_SIGMA,
            "robustness_distributions": list(ROBUSTNESS_DISTRIBUTIONS),
            "theory_sigmas": list(THEORY_SIGMAS),
        },
        "experiments": {
            "normal_mse_crossover": {"results": _score_normal(data)},
            "ideal_distribution_robustness": {"results": _score_robustness(data)},
            "theory_decomposition_alignment": {"results": _score_theory(data)},
            "scale_range_mitigation": {"results": _score_scale_range(data)},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", default="outputs/microscaling_results.json")
    parser.add_argument("--output", default="scoring/scores_train.json")
    args = parser.parse_args()

    scores = evaluate(Path(args.artifact))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2, sort_keys=True))
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
