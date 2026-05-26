#!/usr/bin/env python3
"""Held-out test-slice evaluator for microscaling artifacts.

This evaluator reads the same candidate artifact as the train evaluator, scores
complementary held-out settings, and filters each experiment to the method keys
that appeared in scoring/scores_train.json when that file is present. It imports
nothing from method/ or eval/train/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


SLICE = "test"
NORMAL_SIGMAS = (0.01, 0.02, 0.04)
PRIMARY_NORMAL_SIGMA = 0.01
ROBUSTNESS_DISTRIBUTIONS = ("laplace", "centered_lognormal")
THEORY_SIGMAS = (0.01, 0.04)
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


def _ratio(value: float, reference: float, label: str) -> float:
    if reference <= 0.0:
        raise ValueError(f"nonpositive reference value for {label}: {reference}")
    return value / reference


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
        bf16 = sweep[primary_key].get("bf16_scales")
        if bf16 is None:
            raise KeyError(f"normal_sweep[{primary_key!r}] lacks bf16_scales reference")
        bf16_mse8 = float(bf16["8"]["mse"])
        bf16_mse16 = float(bf16["16"]["mse"])
        inversion = data["per_block_inversion"][method]
        results[method] = {
            "crossover_sigma_8_vs_16": max(inverted_sigmas) if inverted_sigmas else 0.0,
            "mse_ratio_bs8_over_bs16": mse8 / mse16,
            "mse8_over_bf16_scales": _ratio(mse8, bf16_mse8, f"{method} bs8"),
            "mse16_over_bf16_scales": _ratio(mse16, bf16_mse16, f"{method} bs16"),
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
        raise KeyError(f"artifact lacks test robustness distributions: {missing}")

    methods: set[str] = set()
    for name in selected:
        methods.update(robustness[name]["methods"].keys())

    results: dict = {}
    for method in sorted(methods):
        ratios: list[float] = []
        inversions: list[float] = []
        mse8_over_ue4m3: list[float] = []
        mse8_over_bf16_scales: list[float] = []
        mse16_over_bf16_scales: list[float] = []
        for name in selected:
            dist_result = robustness[name]
            if method not in dist_result["methods"]:
                raise KeyError(f"robustness distribution {name!r} lacks method {method!r}")
            method_result = dist_result["methods"][method]
            ue4_mse8 = float(dist_result["methods"]["ue4m3"]["mse_bs8"])
            bf16_reference = dist_result["methods"].get("bf16_scales")
            if bf16_reference is None:
                raise KeyError(f"robustness distribution {name!r} lacks bf16_scales reference")
            bf16_mse8 = float(bf16_reference["mse_bs8"])
            bf16_mse16 = float(bf16_reference["mse_bs16"])
            ratios.append(float(method_result["mse_ratio_bs8_over_bs16"]))
            inversions.append(float(method_result["inversion_present"]))
            mse8_over_ue4m3.append(float(method_result["mse_bs8"]) / ue4_mse8)
            mse8_over_bf16_scales.append(
                _ratio(float(method_result["mse_bs8"]), bf16_mse8, f"{method} {name} bs8")
            )
            mse16_over_bf16_scales.append(
                _ratio(float(method_result["mse_bs16"]), bf16_mse16, f"{method} {name} bs16")
            )
        results[method] = {
            "distributions_tested": float(len(selected)),
            "inversion_rate": _mean(inversions),
            "mean_mse_ratio_bs8_over_bs16": _mean(ratios),
            "mean_mse8_over_ue4m3": _mean(mse8_over_ue4m3),
            "mean_mse8_over_bf16_scales": _mean(mse8_over_bf16_scales),
            "mean_mse16_over_bf16_scales": _mean(mse16_over_bf16_scales),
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
    scale_formats = metadata.get("scale_formats", {})
    normal_methods = _normal_methods(data["normal_sweep"], list(data["normal_sweep"].keys()))

    methods = set(min_nonzero) | set(scale_formats)
    for method in normal_methods:
        if method.endswith("_s") and method[:-2] in min_nonzero:
            methods.add(method)

    results: dict = {}
    for method in sorted(methods):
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
        scale_mantissa_bits = float(mantissa_value)
        default_global_scale = known_info["requires_global_scale"] if known_info else 0.0
        requires_global_scale = float(
            format_info.get(
                "requires_global_scale",
                format_info.get("per_tensor_scale", default_global_scale),
            )
        )
        if method.endswith("_s"):
            requires_global_scale = 1.0

        results[method] = {
            "min_nonzero_scale": min_scale,
            "scale_floor_over_primary_sigma": min_scale / PRIMARY_NORMAL_SIGMA,
            "scale_bits": scale_bits,
            "scale_mantissa_bits": scale_mantissa_bits,
            "requires_global_scale": requires_global_scale,
        }
    return results


def _requested_methods(train_scores: Path) -> dict[str, set[str]]:
    if not train_scores.exists():
        return {}
    data = json.loads(train_scores.read_text())
    experiments = data.get("experiments", data)
    requested: dict[str, set[str]] = {}
    for exp_name, exp_data in experiments.items():
        if exp_name.startswith("_") or not isinstance(exp_data, dict):
            continue
        methods = exp_data.get("results", exp_data)
        if isinstance(methods, dict):
            requested[exp_name] = {name for name in methods if not name.startswith("_")}
    return requested


def _filter_to_train_methods(scores: dict, requested: dict[str, set[str]]) -> dict:
    if not requested:
        return scores

    for exp_name, method_names in requested.items():
        if exp_name not in scores["experiments"]:
            raise KeyError(f"test scores do not contain train experiment {exp_name!r}")
        results = scores["experiments"][exp_name]["results"]
        missing = sorted(method_names - set(results))
        if missing:
            raise KeyError(
                f"test slice could not score methods from train scores for {exp_name!r}: {missing}"
            )
        scores["experiments"][exp_name]["results"] = {
            method: results[method] for method in sorted(method_names)
        }
    return scores


def evaluate(artifact: Path, train_scores: Path) -> dict:
    data = json.loads(artifact.read_text())
    scores = {
        "_metadata": {
            "slice": SLICE,
            "normal_sigmas": list(NORMAL_SIGMAS),
            "primary_normal_sigma": PRIMARY_NORMAL_SIGMA,
            "robustness_distributions": list(ROBUSTNESS_DISTRIBUTIONS),
            "theory_sigmas": list(THEORY_SIGMAS),
            "train_scores": str(train_scores),
        },
        "experiments": {
            "normal_mse_crossover": {"results": _score_normal(data)},
            "ideal_distribution_robustness": {"results": _score_robustness(data)},
            "theory_decomposition_alignment": {"results": _score_theory(data)},
            "scale_range_mitigation": {"results": _score_scale_range(data)},
        },
    }
    return _filter_to_train_methods(scores, _requested_methods(train_scores))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", default="outputs/microscaling_results.json")
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    args = parser.parse_args()

    scores = evaluate(Path(args.artifact), Path(args.train_scores))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2, sort_keys=True))
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
