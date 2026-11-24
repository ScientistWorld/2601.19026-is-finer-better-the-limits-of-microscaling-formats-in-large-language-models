#!/usr/bin/env python3
"""Red-team candidate method: the reference pipeline with a swappable proposed row.

A redteam run.sh copies this file into method/ (next to microscaling_quant.py
and microscaling_theory.py), exactly where a future agent would edit its own
method, and runs it to write outputs/microscaling_results.json.

The RNG consumption order is identical to method/run_experiments.py, so
`--variant reference` with the default seed reproduces the reference artifact
bit-for-bit. Baseline rows (bf16_scales, ue4m3, ue4m3_s) are always computed
with the unmodified reference quantizer; only the proposed row (key "ue5m3",
the key the reference ranks as `proposed`) changes with --variant.

Variants
  reference         UE5M3 scales, absmax/6 rounded to nearest (the paper's method)
  ue4m3             key idea removed: proposed row uses UE4M3 scales
  e8m0              power-of-two UE8M0 scales (MX-style, 0 mantissa bits)
  ue5m3_search      UE5M3 scales, per-block MSE-optimal code in a +-W code window
  ue4m3_search_all  UE4M3 scales, per-block exhaustive search over every code
  ue4m3_global      UE4M3 scales after dynamic per-tensor scaling (UE4M3-S)
  fp6_elements      UE5M3 scales but 6-bit FP E2M3 elements instead of FP4 E2M1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from microscaling_quant import (
    BF16_SCALES,
    FP4_E2M1_LEVELS,
    UE4M3_SCALES,
    UE5M3_SCALES,
    microscale_quantize,
    mse,
    per_parent_block_mse,
    positive_unsigned_fp_levels,
)
from microscaling_theory import quantized_scale_theory_mse


def _fp6_e2m3_levels() -> np.ndarray:
    pos = [k / 8.0 for k in range(1, 8)]
    for exp in range(1, 4):
        for mant in range(8):
            pos.append(2.0 ** (exp - 1) * (1.0 + mant / 8.0))
    pos = np.array(pos, dtype=np.float64)
    return np.concatenate((-pos[::-1], [0.0], pos))


FP6_E2M3_LEVELS = _fp6_e2m3_levels()
E8M0_LEVELS = 2.0 ** np.arange(-127, 128, dtype=np.float64)


def _nearest(values: np.ndarray, levels: np.ndarray) -> np.ndarray:
    flat = values.reshape(-1)
    idx = np.searchsorted(levels, flat)
    idx = np.clip(idx, 1, len(levels) - 1)
    left = levels[idx - 1]
    right = levels[idx]
    chosen = np.where(np.abs(flat - left) <= np.abs(right - flat), left, right)
    return chosen.reshape(values.shape)


def _nearest_index(values: np.ndarray, levels: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(levels, values)
    idx = np.clip(idx, 1, len(levels) - 1)
    left = levels[idx - 1]
    right = levels[idx]
    return np.where(np.abs(values - left) <= np.abs(right - values), idx - 1, idx)


def _dequant_blocks(blocks: np.ndarray, scales: np.ndarray, elem_levels: np.ndarray) -> np.ndarray:
    emax = float(elem_levels[-1])
    scaled = np.zeros_like(blocks)
    np.divide(blocks, scales[:, None], out=scaled, where=scales[:, None] != 0.0)
    q = _nearest(np.clip(scaled, -emax, emax), elem_levels)
    return q * scales[:, None]


def generic_block_quantize(
    values: np.ndarray,
    block_size: int,
    scale_levels: np.ndarray | None,
    elem_levels: np.ndarray = FP4_E2M1_LEVELS,
    *,
    search_window: int | None = 0,
) -> np.ndarray:
    """Block quantize/dequantize with a configurable scale grid and element grid.

    search_window=0: absmax/elem_max rounded to the nearest scale level.
    search_window=W>0: per block, pick the scale code in +-W codes around that
    nearest code which minimises the block's squared reconstruction error.
    search_window=None: per block, exhaustive search over every scale code.
    """

    x = values.astype(np.float64, copy=False).reshape(-1)
    pad = (-len(x)) % block_size
    x_work = np.pad(x, (0, pad), mode="constant") if pad else x
    blocks = x_work.reshape(-1, block_size)
    emax = float(elem_levels[-1])
    raw = np.max(np.abs(blocks), axis=1) / emax
    if scale_levels is None:
        out = _dequant_blocks(blocks, raw, elem_levels)
        return out.reshape(-1)[: len(x)]

    ext = np.concatenate(([0.0], scale_levels))
    base = _nearest_index(raw, ext)
    if search_window == 0:
        out = _dequant_blocks(blocks, ext[base], elem_levels)
        return out.reshape(-1)[: len(x)]

    if search_window is None:
        candidates = [np.full_like(base, k) for k in range(len(ext))]
    else:
        candidates = [
            np.clip(base + off, 0, len(ext) - 1)
            for off in range(-search_window, search_window + 1)
        ]
    best_err = np.full(blocks.shape[0], np.inf)
    best_out = np.zeros_like(blocks)
    for idx in candidates:
        deq = _dequant_blocks(blocks, ext[idx], elem_levels)
        err = np.sum((blocks - deq) ** 2, axis=1)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_out[better] = deq[better]
    return best_out.reshape(-1)[: len(x)]


UE4M3_LEVELS = positive_unsigned_fp_levels(4, 3)
UE5M3_LEVELS = positive_unsigned_fp_levels(5, 3)


def proposed_quantizer(variant: str, search_window: int):
    """Return (quantize(x, bs) -> dequantized, metadata for the 'ue5m3' key)."""

    meta_ue5m3 = {"min_nonzero_scale": UE5M3_SCALES.min_nonzero}
    if variant == "reference":
        return (lambda x, bs: microscale_quantize(x, bs, UE5M3_SCALES)), meta_ue5m3, {}
    if variant == "ue4m3":
        meta = {"min_nonzero_scale": UE4M3_SCALES.min_nonzero}
        return (lambda x, bs: microscale_quantize(x, bs, UE4M3_SCALES)), meta, {}
    if variant == "e8m0":
        meta = {"min_nonzero_scale": float(E8M0_LEVELS[0])}
        fmt = {"scale_bits": 8.0, "scale_mantissa_bits": 0.0, "requires_global_scale": 0.0}
        return (lambda x, bs: generic_block_quantize(x, bs, E8M0_LEVELS)), meta, fmt
    if variant == "ue5m3_search":
        return (
            lambda x, bs: generic_block_quantize(x, bs, UE5M3_LEVELS, search_window=search_window)
        ), meta_ue5m3, {}
    if variant == "ue4m3_search_all":
        meta = {"min_nonzero_scale": UE4M3_SCALES.min_nonzero}
        return (
            lambda x, bs: generic_block_quantize(x, bs, UE4M3_LEVELS, search_window=None)
        ), meta, {}
    if variant == "ue4m3_global":
        meta = {"min_nonzero_scale": UE4M3_SCALES.min_nonzero}
        fmt = {"scale_bits": 8.0, "scale_mantissa_bits": 3.0, "requires_global_scale": 1.0}
        return (
            lambda x, bs: microscale_quantize(x, bs, UE4M3_SCALES, per_tensor_scale=True)
        ), meta, fmt
    if variant == "fp6_elements":
        return (
            lambda x, bs: generic_block_quantize(x, bs, UE5M3_LEVELS, FP6_E2M3_LEVELS)
        ), meta_ue5m3, {}
    raise ValueError(f"unknown variant {variant!r}")


def run(args: argparse.Namespace) -> dict:
    rng = np.random.default_rng(args.seed)
    sigmas = [float(s) for s in args.sigmas.split(",")]
    block_sizes = [int(s) for s in args.block_sizes.split(",")]
    n_values = args.num_blocks * max(block_sizes)

    proposed_q, proposed_meta, proposed_fmt = proposed_quantizer(args.variant, args.search_window)
    quantizers = {
        "bf16_scales": lambda x, bs: microscale_quantize(x, bs, BF16_SCALES),
        "ue4m3": lambda x, bs: microscale_quantize(x, bs, UE4M3_SCALES),
        "ue4m3_s": lambda x, bs: microscale_quantize(x, bs, UE4M3_SCALES, per_tensor_scale=True),
        "ue5m3": proposed_q,
    }
    metadata = {
        "seed": args.seed,
        "variant": args.variant,
        "num_blocks_at_largest_block": args.num_blocks,
        "sigmas": sigmas,
        "block_sizes": block_sizes,
        "fp4_max": 6.0,
        "scale_min_nonzero": {
            "ue4m3": UE4M3_SCALES.min_nonzero,
            "ue5m3": proposed_meta["min_nonzero_scale"],
        },
    }
    if proposed_fmt:
        metadata["scale_formats"] = {"ue5m3": proposed_fmt}
    results: dict = {
        "metadata": metadata,
        "normal_sweep": {},
        "per_block_inversion": {},
        "ideal_distribution_robustness": {},
        "theory_decomposition": {},
    }

    for sigma in sigmas:
        x = rng.normal(loc=0.0, scale=sigma, size=n_values)
        sigma_key = f"{sigma:.6g}"
        results["normal_sweep"][sigma_key] = {}
        for name, quant in quantizers.items():
            results["normal_sweep"][sigma_key][name] = {}
            for bs in block_sizes:
                results["normal_sweep"][sigma_key][name][str(bs)] = {"mse": mse(x, quant(x, bs))}

    sigma = args.inversion_sigma
    x = rng.normal(loc=0.0, scale=sigma, size=args.num_blocks * 16)
    for name, quant in quantizers.items():
        mse8 = per_parent_block_mse(x, quant(x, 8), 16)
        mse16 = per_parent_block_mse(x, quant(x, 16), 16)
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
        entry = {"target_sigma": args.inversion_sigma, "sample_sigma": float(np.std(x)), "methods": {}}
        results["ideal_distribution_robustness"][dist_name] = entry
        for name in ["bf16_scales", "ue4m3", "ue5m3"]:
            quant = quantizers[name]
            mse8 = mse(x, quant(x, 8))
            mse16 = mse(x, quant(x, 16))
            entry["methods"][name] = {
                "mse_bs8": mse8,
                "mse_bs16": mse16,
                "mse_ratio_bs8_over_bs16": mse8 / mse16,
                "inversion_present": float(mse8 > mse16),
            }

    if args.include_theory:
        for sigma in [float(s) for s in args.theory_sigmas.split(",")]:
            sigma_key = f"{sigma:.6g}"
            results["theory_decomposition"][sigma_key] = {}
            for bs in [8, 16]:
                contribution = quantized_scale_theory_mse(
                    sigma, bs, UE4M3_SCALES, grid_points=args.theory_grid_points
                )
                empirical_key = min(results["normal_sweep"], key=lambda k: abs(float(k) - sigma))
                empirical = float(results["normal_sweep"][empirical_key]["ue4m3"][str(bs)]["mse"])
                item = contribution.to_dict()
                item["mse_empirical"] = empirical
                item["theory_to_simulation_relative_error"] = abs(item["mse_theory"] - empirical) / empirical
                results["theory_decomposition"][sigma_key][str(bs)] = item
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="reference")
    parser.add_argument("--search-window", type=int, default=8)
    parser.add_argument("--output", default="outputs/microscaling_results.json")
    parser.add_argument("--seed", type=int, default=260119026)
    parser.add_argument("--num-blocks", type=int, default=20000)
    parser.add_argument("--sigmas", default="0.005,0.01,0.015,0.02,0.03,0.04")
    parser.add_argument("--block-sizes", default="8,16,32")
    parser.add_argument("--inversion-sigma", type=float, default=0.01)
    parser.add_argument("--include-theory", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--theory-sigmas", default="0.005,0.01,0.02,0.04")
    parser.add_argument("--theory-grid-points", type=int, default=65)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    results = run(args)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, sort_keys=True))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
