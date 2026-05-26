#!/usr/bin/env python3
"""Run the paper's minimum FP4 microscaling reproduction experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from microscaling_quant import (
    BF16_SCALES,
    UE4M3_SCALES,
    UE5M3_SCALES,
    microscale_quantize,
    mse,
    per_parent_block_mse,
)
from microscaling_theory import quantized_scale_theory_mse


def run(args: argparse.Namespace) -> dict:
    rng = np.random.default_rng(args.seed)
    sigmas = [float(s) for s in args.sigmas.split(",")]
    block_sizes = [int(s) for s in args.block_sizes.split(",")]
    n_values = args.num_blocks * max(block_sizes)

    formats = {
        "bf16_scales": (BF16_SCALES, False),
        "ue4m3": (UE4M3_SCALES, False),
        "ue4m3_s": (UE4M3_SCALES, True),
        "ue5m3": (UE5M3_SCALES, False),
    }
    results: dict = {
        "metadata": {
            "seed": args.seed,
            "num_blocks_at_largest_block": args.num_blocks,
            "sigmas": sigmas,
            "block_sizes": block_sizes,
            "fp4_max": 6.0,
            "scale_min_nonzero": {
                "ue4m3": UE4M3_SCALES.min_nonzero,
                "ue5m3": UE5M3_SCALES.min_nonzero,
            },
        },
        "normal_sweep": {},
        "per_block_inversion": {},
        "ideal_distribution_robustness": {},
        "theory_decomposition": {},
    }

    for sigma in sigmas:
        x = rng.normal(loc=0.0, scale=sigma, size=n_values)
        sigma_key = f"{sigma:.6g}"
        results["normal_sweep"][sigma_key] = {}
        for name, (scale_format, per_tensor) in formats.items():
            results["normal_sweep"][sigma_key][name] = {}
            for bs in block_sizes:
                q = microscale_quantize(x, bs, scale_format, per_tensor_scale=per_tensor)
                results["normal_sweep"][sigma_key][name][str(bs)] = {
                    "mse": mse(x, q),
                }

    sigma = args.inversion_sigma
    x = rng.normal(loc=0.0, scale=sigma, size=args.num_blocks * 16)
    for name, (scale_format, per_tensor) in formats.items():
        q8 = microscale_quantize(x, 8, scale_format, per_tensor_scale=per_tensor)
        q16 = microscale_quantize(x, 16, scale_format, per_tensor_scale=per_tensor)
        mse8 = per_parent_block_mse(x, q8, 16)
        mse16 = per_parent_block_mse(x, q16, 16)
        results["per_block_inversion"][name] = {
            "sigma": sigma,
            "parent_block": 16,
            "fraction_bs8_worse_than_bs16": float(np.mean(mse8 > mse16)),
            "mean_mse_bs8": float(np.mean(mse8)),
            "mean_mse_bs16": float(np.mean(mse16)),
            "mse_ratio_bs8_over_bs16": float(np.mean(mse8) / np.mean(mse16)),
        }

    distributions = {
        "normal": lambda n: rng.normal(loc=0.0, scale=1.0, size=n),
        "laplace": lambda n: rng.laplace(loc=0.0, scale=1.0, size=n),
        "uniform": lambda n: rng.uniform(low=-1.0, high=1.0, size=n),
        "student_t_df3": lambda n: rng.standard_t(df=3.0, size=n),
        "centered_lognormal": lambda n: rng.lognormal(mean=0.0, sigma=0.75, size=n),
    }
    for dist_name, sampler in distributions.items():
        x = sampler(args.num_blocks * 16).astype(np.float64, copy=False)
        x = x - float(np.mean(x))
        std = float(np.std(x))
        if std > 0.0:
            x = x / std * args.inversion_sigma
        results["ideal_distribution_robustness"][dist_name] = {
            "target_sigma": args.inversion_sigma,
            "sample_sigma": float(np.std(x)),
            "methods": {},
        }
        for name in ["bf16_scales", "ue4m3", "ue5m3"]:
            scale_format, per_tensor = formats[name]
            q8 = microscale_quantize(x, 8, scale_format, per_tensor_scale=per_tensor)
            q16 = microscale_quantize(x, 16, scale_format, per_tensor_scale=per_tensor)
            mse8 = mse(x, q8)
            mse16 = mse(x, q16)
            results["ideal_distribution_robustness"][dist_name]["methods"][name] = {
                "mse_bs8": mse8,
                "mse_bs16": mse16,
                "mse_ratio_bs8_over_bs16": mse8 / mse16,
                "inversion_present": float(mse8 > mse16),
            }

    if args.include_theory:
        theory_sigmas = [float(s) for s in args.theory_sigmas.split(",")]
        for sigma in theory_sigmas:
            sigma_key = f"{sigma:.6g}"
            results["theory_decomposition"][sigma_key] = {}
            for bs in [8, 16]:
                contribution = quantized_scale_theory_mse(
                    sigma,
                    bs,
                    UE4M3_SCALES,
                    grid_points=args.theory_grid_points,
                )
                empirical_key = min(results["normal_sweep"], key=lambda k: abs(float(k) - sigma))
                empirical = float(results["normal_sweep"][empirical_key]["ue4m3"][str(bs)]["mse"])
                item = contribution.to_dict()
                item["mse_empirical"] = empirical
                item["theory_to_simulation_relative_error"] = abs(item["mse_theory"] - empirical) / empirical
                results["theory_decomposition"][sigma_key][str(bs)] = item

    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="outputs/microscaling_results.json")
    parser.add_argument("--seed", type=int, default=260119026)
    parser.add_argument("--num-blocks", type=int, default=20000)
    parser.add_argument("--sigmas", default="0.005,0.01,0.015,0.02,0.03,0.04")
    parser.add_argument("--block-sizes", default="8,16,32")
    parser.add_argument("--inversion-sigma", type=float, default=0.01)
    parser.add_argument("--include-theory", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--theory-sigmas", default="0.005,0.01,0.02,0.04")
    parser.add_argument("--theory-grid-points", type=int, default=65)
    args = parser.parse_args()

    results = run(args)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, sort_keys=True))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
