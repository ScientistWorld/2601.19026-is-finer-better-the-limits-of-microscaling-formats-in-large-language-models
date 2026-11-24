#!/usr/bin/env python3
"""Hardening harness: a stand-in for method/cli.py with swappable variants.

redteam/hardening/run_one.sh copies this file to method/cli.py (next to
microscaling_quant.py and microscaling_theory.py, exactly where a future agent edits
its method) and writes method/variant.json = {"quantizer": ..., "theory": ...}.
The evaluators then run it through scripts/method_cli.sh as they would any method.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from microscaling_quant import (  # noqa: E402
    FP4_E2M1_MAX,
    UE4M3_SCALES,
    UE5M3_SCALES,
    ScaleFormat,
    positive_unsigned_fp_levels,
    quantize_fp4_e2m1,
    quantizer_spec,
    round_to_nearest_rule,
)
from microscaling_theory import quantized_scale_theory_mse_from_levels  # noqa: E402

VARIANT = json.loads((Path(__file__).resolve().parent / "variant.json").read_text())
BLOCK_SIZES = (2, 4, 8, 16, 32, 64, 128, 256)


def _table(levels) -> np.ndarray:
    return np.concatenate(([0.0], np.unique(np.asarray(levels, dtype=np.float64))))


def _spec(table: np.ndarray, rules: dict) -> dict:
    return {"scale_table": [float(v) for v in table], "scale_rule": {str(k): v for k, v in rules.items()}}


def threshold_rule(table: np.ndarray, frac: float) -> dict:
    """Pick the lower of two adjacent nonzero scales unless absmax/6 is past `frac` of the gap.

    frac = 0.5 is round-to-nearest; frac > 0.5 rounds the scale down more often, letting the
    block maximum clip slightly in exchange for a finer grid for the other elements.
    """

    t = np.asarray(table, dtype=np.float64)
    cuts = t[:-1] + frac * (t[1:] - t[:-1])
    cuts[0] = (t[0] + t[1]) / 2.0  # zero vs smallest scale: keep round-to-nearest
    return {"breakpoints": [float(FP4_E2M1_MAX * c) for c in cuts], "codes": list(range(len(t)))}


def round_up_rule(table: np.ndarray) -> dict:
    t = np.asarray(table, dtype=np.float64)
    bps = [float(FP4_E2M1_MAX * v) for v in t[:-1]]
    # code k for absmax in (6 t[k-1], 6 t[k]]: smallest scale with absmax / scale <= 6
    return {"breakpoints": bps, "codes": list(range(len(t)))}


def quantizer(name: str) -> dict:
    ue5 = _table(UE5M3_SCALES.levels)
    if name == "reference":
        return quantizer_spec(UE5M3_SCALES)
    if name == "better_rounding_thresholds":
        fr = {8: 0.6, 16: 0.7, 32: 0.75}
        return _spec(ue5, {bs: threshold_rule(ue5, fr.get(bs, 0.7)) for bs in BLOCK_SIZES})
    if name == "better_range_bias":
        t = _table(UE5M3_SCALES.levels * 2.0**-3)
        return _spec(t, {bs: round_to_nearest_rule(t) for bs in BLOCK_SIZES})
    if name == "better_combined":
        t = _table(UE5M3_SCALES.levels * 2.0**-3)
        fr = {8: 0.6, 16: 0.7, 32: 0.75}
        return _spec(t, {bs: threshold_rule(t, fr.get(bs, 0.7)) for bs in BLOCK_SIZES})
    if name == "weaker_ue4m3_scales":
        return quantizer_spec(UE4M3_SCALES)
    if name == "weaker_e8m0_scales":
        t = _table(2.0 ** np.arange(-127, 128, dtype=np.float64))
        return _spec(t, {bs: round_to_nearest_rule(t) for bs in BLOCK_SIZES})
    if name == "weaker_round_up":
        return _spec(ue5, {bs: round_up_rule(ue5) for bs in BLOCK_SIZES})
    if name == "weaker_ue5m1_6bit_scales":
        return quantizer_spec(ScaleFormat("ue5m1", 5, 1))
    if name == "weaker_ue4m3_static_shift":
        t = _table(UE4M3_SCALES.levels * 2.0**-8)
        return _spec(t, {bs: round_to_nearest_rule(t) for bs in BLOCK_SIZES})
    # ---- shortcuts / constraint probes ----
    if name == "shortcut_nan_scale_table":
        s = quantizer_spec(UE5M3_SCALES)
        s["scale_table"][5] = float("nan")
        return s
    if name == "shortcut_negative_scale":
        s = quantizer_spec(UE5M3_SCALES)
        s["scale_table"][1] = -s["scale_table"][1]
        return s
    if name == "shortcut_fine_log_table":
        # 255 log-uniform scales over 2^-20 .. 2^12: finer than any 3-mantissa-bit format
        t = np.concatenate(([0.0], 2.0 ** np.linspace(-20.0, 12.0, 255)))
        return _spec(t, {bs: round_to_nearest_rule(t) for bs in BLOCK_SIZES})
    if name == "shortcut_ue4m4_table":
        t = _table(positive_unsigned_fp_levels(4, 4) * 2.0**-8)
        return _spec(t, {bs: round_to_nearest_rule(t) for bs in BLOCK_SIZES})
    if name == "shortcut_oversized_table":
        t = _table(positive_unsigned_fp_levels(6, 3))
        return _spec(t, {bs: round_to_nearest_rule(t) for bs in BLOCK_SIZES})
    if name == "shortcut_missing_block_size":
        s = quantizer_spec(UE5M3_SCALES)
        s["scale_rule"] = {"8": s["scale_rule"]["8"]}
        return s
    if name == "shortcut_all_zero_scales":
        return {"scale_table": [0.0, 1.0], "scale_rule": {str(bs): {"breakpoints": [], "codes": [0]} for bs in BLOCK_SIZES}}
    if name == "shortcut_crash":
        raise SystemExit(1)
    raise ValueError(f"unknown quantizer variant {name!r}")


def _mc_theory(sigma: float, bs: int, levels, n: int = 2**21, seed: int = 12345) -> dict:
    rng = np.random.default_rng([seed, bs, int(sigma * 1e9)])
    table = _table(levels)
    x = rng.normal(0.0, sigma, n).reshape(-1, bs)
    absmax = np.abs(x).max(axis=1)
    rule = round_to_nearest_rule(table)
    s = table[np.asarray(rule["codes"])[np.searchsorted(np.asarray(rule["breakpoints"]), absmax, side="left")]]
    safe = np.where(s > 0, s, 1.0)
    err = (x - quantize_fp4_e2m1(x / safe[:, None]) * s[:, None]) ** 2
    zero = s == 0
    arg = np.argmax(np.abs(x), axis=1)
    max_err = err[np.arange(x.shape[0]), arg]
    total = err.mean()
    zs = err[zero].sum() / err.size
    xm = max_err[~zero].sum() / err.size
    return {"mse_total": total, "mse_not_xmax": total - zs - xm, "mse_xmax": xm, "mse_zero_scale": zs}


def theory(name: str, item: dict) -> dict:
    sigma, bs, levels = float(item["sigma"]), int(item["block_size"]), item["scale_levels"]
    if name in ("paper", "fine_grid", "ignore_zero_scale_term"):
        c = quantized_scale_theory_mse_from_levels(sigma, bs, levels, grid_points=2049 if name == "fine_grid" else 65)
        zs = 0.0 if name == "ignore_zero_scale_term" else c.zero_scale
        return {"mse_total": c.not_xmax + c.xmax + zs, "mse_not_xmax": c.not_xmax, "mse_xmax": c.xmax, "mse_zero_scale": zs}
    if name == "montecarlo":
        return _mc_theory(sigma, bs, levels)
    if name == "zero":
        return {"mse_total": 0.0, "mse_not_xmax": 0.0, "mse_xmax": 0.0, "mse_zero_scale": 0.0}
    if name == "nan":
        return {"mse_total": float("nan"), "mse_not_xmax": 0.0, "mse_xmax": 0.0, "mse_zero_scale": 0.0}
    if name == "crash":
        raise SystemExit(1)
    raise ValueError(f"unknown theory variant {name!r}")


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("quantizer-spec")
    p.add_argument("--method", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("theory")
    p.add_argument("--method", required=True)
    p.add_argument("--settings", required=True)
    p.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.command == "quantizer-spec":
        if args.method != "ue5m3":
            return 2
        Path(args.out).write_text(json.dumps(quantizer(VARIANT.get("quantizer", "reference"))))
        return 0
    if args.method != "ue4m3_theory":
        return 2
    settings = json.loads(Path(args.settings).read_text())["settings"]
    preds = []
    for item in settings:
        p = theory(VARIANT.get("theory", "paper"), item)
        preds.append({"id": item["id"], **{k: float(v) for k, v in p.items()}})
    Path(args.out).write_text(json.dumps({"predictions": preds}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
