#!/usr/bin/env python3
"""Visible train evaluator for the FP4 microscaling gym (same measurement as the hidden test,
on its own seed and interleaved settings).

The evaluator runs the method on disk only through `scripts/method_cli.sh`, and it
recomputes every scored number itself:

* Quantizer slots: the method hands over a declarative quantizer (the decoded value
  of every 8-bit scale code plus a rule mapping a block's absolute maximum to a
  scale code, per block size). The test tensors are drawn here, in memory, from a
  seed that only this file holds; they never leave this process. The evaluator
  rounds elements to FP4 E2M1, dequantizes and measures the MSE.
* Theory slots: the method predicts the expected MSE for settings it is given
  (sigma, block size, scale levels). The evaluator simulates those settings only
  after the predictions are written, and compares.
* Baselines (BF16 scales, UE4M3, UE4M3 with per-tensor scaling) are computed here.

Any failure of a method slot (crash, malformed output, a broken format constraint,
non-finite prediction) marks the run failed: every proposed row in every
experiment then gets that metric's worst value. Imports nothing from method/ or
eval/test/.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[2]
SLICE = "train"
SEED = 260119026  # visible draw; the hidden test uses a different seed

BLOCK_SIZES = (8, 16, 32)

# Same endpoints as the hidden test (equal difficulty at the narrow end), interleaved interior.
NORMAL_SIGMAS = (0.005,) + tuple(0.005 * 2.0 ** ((k + 0.5) / 2.0) for k in range(6)) + (0.04,)
NORMAL_NUM_VALUES = 2**19
PARENT_BLOCK_SIGMA = 0.012

ROBUST_DISTRIBUTIONS = ("logistic", "student_t_df5", "centered_gamma_k2", "gaussian_mixture_10pct_x3")
ROBUST_SIGMAS = (0.005, 0.00707, 0.01414, 0.02)
ROBUST_NUM_VALUES = 2**18
ROBUST_BLOCK_SIZES = (8, 16)

RANGE_SHAPES = ("normal", "student_t_df3")
RANGE_LOG10_SIGMAS = (-4.6,) + tuple(round(-4.4 + 0.4 * k, 6) for k in range(16)) + (1.8,)  # 2.5e-5 .. 63
RANGE_NUM_VALUES = 2**16
RANGE_BLOCK_SIZES = (8, 16)

THEORY_UE4M3_SIGMAS = (0.0042, 0.006, 0.0085, 0.012, 0.017, 0.024, 0.034, 0.048)
THEORY_UE5M3_SIGMAS = (7e-5, 1.4e-4, 1.4e-3)
THEORY_BLOCK_SIZES = (8, 16, 32)
THEORY_NUM_VALUES = 2**20
THEORY_TOLERANCE = 0.20

# Format constraints every quantizer slot must satisfy.
MAX_SCALE_CODES = 256  # 8-bit scale storage
MAX_SCALE_MANTISSA_BITS = 3  # same multiplier cost as UE4M3
MAX_BREAKPOINTS = 65536
SCALE_VALUE_MAX = 2.0**127
SCALE_VALUE_MIN_POSITIVE = 2.0**-149

QUANTIZER_SLOTS = ("ue5m3",)
THEORY_SLOTS = ("ue4m3_theory",)

EXPERIMENT_ROWS = {
    "normal_mse_crossover": ("bf16_scales", "ue4m3", "ue4m3_s", "ue5m3"),
    "ideal_distribution_robustness": ("bf16_scales", "ue4m3", "ue4m3_s", "ue5m3"),
    "scale_range_mitigation": ("bf16_scales", "ue4m3", "ue4m3_s", "ue5m3"),
    "theory_decomposition_alignment": ("bf16_scales", "ue4m3_theory"),
}
PROPOSED_ROWS = {"ue5m3", "ue4m3_theory"}

FP4_LEVELS = np.array(
    [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64
)
FP4_MIDPOINTS = (FP4_LEVELS[1:] + FP4_LEVELS[:-1]) / 2.0
FP4_MAX = 6.0
BF16_MIN_POSITIVE = 2.0**-133


class MethodFailure(Exception):
    pass


# ----------------------------------------------------------------------------
# Number formats
# ----------------------------------------------------------------------------


def unsigned_fp_levels(exponent_bits: int, mantissa_bits: int) -> np.ndarray:
    """Distinct positive values of an unsigned IEEE-style float with subnormals.

    The all-ones code is reserved (NaN), as in FP8 E4M3: UE4M3 tops out at 448.
    """

    bias = 2 ** (exponent_bits - 1) - 1
    values = {i / 2**mantissa_bits * 2.0 ** (1 - bias) for i in range(1, 2**mantissa_bits)}
    for exp_code in range(1, 2**exponent_bits):
        for mant_code in range(2**mantissa_bits):
            if exp_code == 2**exponent_bits - 1 and mant_code == 2**mantissa_bits - 1:
                continue
            values.add(2.0 ** (exp_code - bias) * (1.0 + mant_code / 2**mantissa_bits))
    return np.array(sorted(values), dtype=np.float64)


UE4M3_LEVELS = unsigned_fp_levels(4, 3)
UE5M3_LEVELS = unsigned_fp_levels(5, 3)
UE4M3_TABLE = np.concatenate(([0.0], UE4M3_LEVELS))
UE4M3_MAX = float(UE4M3_LEVELS[-1])


def mantissa_bits(value: float) -> int:
    """Fraction bits needed after the leading one to represent `value` exactly."""

    frac, _ = math.frexp(value)
    k = int(frac * 2**53)
    trailing_zeros = (k & -k).bit_length() - 1
    return 52 - trailing_zeros


def round_bf16(values: np.ndarray) -> np.ndarray:
    as32 = values.astype(np.float32)
    bits = as32.view(np.uint32).astype(np.uint64)
    rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) << 16
    return rounded.astype(np.uint32).view(np.float32).astype(np.float64)


def fp4_round(y: np.ndarray) -> np.ndarray:
    """Nearest FP4 E2M1 level (saturating at +-6; exact midpoints go to the lower level)."""

    return FP4_LEVELS[np.searchsorted(FP4_MIDPOINTS, y, side="left")]


def dequantize(blocks: np.ndarray, scales: np.ndarray) -> np.ndarray:
    safe = np.where(scales > 0.0, scales, 1.0)
    q = fp4_round(blocks / safe[:, None])
    return q * scales[:, None]


class TableRule:
    """Scale = table[codes[searchsorted(breakpoints, absmax, 'left')]]."""

    def __init__(self, table: np.ndarray, breakpoints: np.ndarray, codes: np.ndarray):
        self.table = table
        self.breakpoints = breakpoints
        self.codes = codes

    def __call__(self, absmax: np.ndarray) -> np.ndarray:
        return self.table[self.codes[np.searchsorted(self.breakpoints, absmax, side="left")]]


def rtn_rule(table: np.ndarray) -> TableRule:
    table = np.asarray(table, dtype=np.float64)
    return TableRule(table, FP4_MAX * (table[1:] + table[:-1]) / 2.0, np.arange(len(table)))


UE4M3_RTN = rtn_rule(UE4M3_TABLE)


class Quantizer:
    """Maps (block absmax, block size, tensor absmax) to the effective block scale."""

    def __init__(self, name: str, kind: str, rules: dict | None = None, table: np.ndarray | None = None):
        self.name = name
        self.kind = kind
        self.rules = rules or {}
        self.table = table

    def scales(self, absmax: np.ndarray, block_size: int, tensor_absmax: float) -> np.ndarray:
        if self.kind == "bf16":
            return round_bf16(absmax / FP4_MAX)
        if self.kind == "ue4m3_global":
            if tensor_absmax <= 0.0:
                return np.zeros_like(absmax)
            g = FP4_MAX * UE4M3_MAX / tensor_absmax
            return UE4M3_RTN(absmax * g) / g
        return self.rules[block_size](absmax)

    def diagnostics(self) -> dict:
        if self.kind == "bf16":
            return {"min_nonzero_scale": BF16_MIN_POSITIVE, "scale_mantissa_bits": 7.0, "requires_global_scale": 0.0}
        positive = self.table[self.table > 0.0]
        return {
            "min_nonzero_scale": float(positive.min()),
            "scale_mantissa_bits": float(max(mantissa_bits(float(v)) for v in positive)),
            "requires_global_scale": 1.0 if self.kind == "ue4m3_global" else 0.0,
        }


def baseline_quantizers() -> dict:
    ue4m3 = Quantizer("ue4m3", "table", {bs: UE4M3_RTN for bs in BLOCK_SIZES}, UE4M3_TABLE)
    return {
        "bf16_scales": Quantizer("bf16_scales", "bf16"),
        "ue4m3": ue4m3,
        "ue4m3_s": Quantizer("ue4m3_s", "ue4m3_global", None, UE4M3_TABLE),
    }


# ----------------------------------------------------------------------------
# Running the method on disk
# ----------------------------------------------------------------------------


def run_method_cli(args: list[str], workdir: Path, label: str) -> None:
    log = workdir / f"{label}.log"
    with log.open("w") as fh:
        proc = subprocess.run(
            ["bash", str(WORKSPACE / "scripts" / "method_cli.sh"), *args],
            cwd=str(WORKSPACE),
            stdout=fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            check=False,
        )
    if proc.returncode != 0:
        tail = log.read_text()[-2000:]
        raise MethodFailure(f"{label}: scripts/method_cli.sh exited {proc.returncode}: {tail}")


def _finite_float(value, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MethodFailure(f"{what} is not a number: {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise MethodFailure(f"{what} is not finite: {value!r}")
    return value


def load_quantizer_spec(slot: str, workdir: Path) -> Quantizer:
    out = workdir / f"spec_{slot}.json"
    run_method_cli(["quantizer-spec", "--method", slot, "--out", str(out)], workdir, f"spec_{slot}")
    try:
        spec = json.loads(out.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise MethodFailure(f"{slot}: unreadable quantizer spec: {exc}") from exc
    if not isinstance(spec, dict):
        raise MethodFailure(f"{slot}: spec must be a JSON object")

    raw_table = spec.get("scale_table")
    if not isinstance(raw_table, list) or not (1 <= len(raw_table) <= MAX_SCALE_CODES):
        raise MethodFailure(f"{slot}: scale_table must list 1..{MAX_SCALE_CODES} decoded scale values")
    table = np.array([_finite_float(v, f"{slot}: scale_table entry") for v in raw_table], dtype=np.float64)
    if np.any(table < 0.0):
        raise MethodFailure(f"{slot}: negative scale value")
    positive = table[table > 0.0]
    if positive.size == 0:
        raise MethodFailure(f"{slot}: scale_table has no positive value")
    if positive.max() > SCALE_VALUE_MAX or positive.min() < SCALE_VALUE_MIN_POSITIVE:
        raise MethodFailure(f"{slot}: scale value outside [2^-149, 2^127]")
    worst_bits = max(mantissa_bits(float(v)) for v in positive)
    if worst_bits > MAX_SCALE_MANTISSA_BITS:
        raise MethodFailure(
            f"{slot}: a scale value needs {worst_bits} mantissa bits (limit {MAX_SCALE_MANTISSA_BITS})"
        )

    raw_rules = spec.get("scale_rule")
    if not isinstance(raw_rules, dict):
        raise MethodFailure(f"{slot}: scale_rule must map block size -> rule")
    rules = {}
    for bs in BLOCK_SIZES:
        rule = raw_rules.get(str(bs))
        if not isinstance(rule, dict):
            raise MethodFailure(f"{slot}: scale_rule lacks block size {bs}")
        bps = rule.get("breakpoints")
        codes = rule.get("codes")
        if not isinstance(bps, list) or not isinstance(codes, list):
            raise MethodFailure(f"{slot}: rule for block size {bs} needs lists 'breakpoints' and 'codes'")
        if len(bps) > MAX_BREAKPOINTS or len(codes) != len(bps) + 1:
            raise MethodFailure(f"{slot}: rule for block size {bs} needs len(codes) == len(breakpoints) + 1")
        bp_arr = np.array([_finite_float(v, f"{slot}: breakpoint") for v in bps], dtype=np.float64)
        if bp_arr.size and (np.any(bp_arr < 0.0) or np.any(np.diff(bp_arr) <= 0.0)):
            raise MethodFailure(f"{slot}: breakpoints for block size {bs} must be >= 0 and strictly increasing")
        code_arr = []
        for c in codes:
            if isinstance(c, bool) or not isinstance(c, int) or not (0 <= c < len(table)):
                raise MethodFailure(f"{slot}: rule code {c!r} is not a valid scale code")
            code_arr.append(c)
        rules[bs] = TableRule(table, bp_arr, np.array(code_arr, dtype=np.int64))
    return Quantizer(slot, "table", rules, table)


def theory_settings() -> list[dict]:
    settings = []
    for name, levels, sigmas in (
        ("ue4m3", UE4M3_LEVELS, THEORY_UE4M3_SIGMAS),
        ("ue5m3", UE5M3_LEVELS, THEORY_UE5M3_SIGMAS),
    ):
        exp_bits = 4 if name == "ue4m3" else 5
        for bs in THEORY_BLOCK_SIZES:
            for sigma in sigmas:
                settings.append(
                    {
                        "id": f"{name}_bs{bs}_s{sigma:.6g}",
                        "scale_format": name,
                        "scale_exponent_bits": exp_bits,
                        "scale_mantissa_bits": 3,
                        "scale_levels": [float(v) for v in levels],
                        "element_format": "fp4_e2m1",
                        "sigma": float(sigma),
                        "block_size": int(bs),
                    }
                )
    return settings


def load_theory_predictions(slot: str, settings: list[dict], workdir: Path) -> dict:
    settings_path = workdir / f"theory_settings_{slot}.json"
    out = workdir / f"theory_{slot}.json"
    settings_path.write_text(json.dumps({"settings": settings}))
    run_method_cli(
        ["theory", "--method", slot, "--settings", str(settings_path), "--out", str(out)], workdir, f"theory_{slot}"
    )
    try:
        data = json.loads(out.read_text())
        items = data["predictions"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise MethodFailure(f"{slot}: unreadable theory predictions: {exc}") from exc
    if not isinstance(items, list):
        raise MethodFailure(f"{slot}: predictions must be a list")
    preds = {}
    for item in items:
        if not isinstance(item, dict) or "id" not in item:
            raise MethodFailure(f"{slot}: malformed prediction {item!r}")
        values = {}
        for key in ("mse_total", "mse_not_xmax", "mse_xmax", "mse_zero_scale"):
            v = _finite_float(item.get(key), f"{slot}: {key}")
            if v < 0.0:
                raise MethodFailure(f"{slot}: negative {key}")
            values[key] = v
        preds[str(item["id"])] = values
    missing = [s["id"] for s in settings if s["id"] not in preds]
    if missing:
        raise MethodFailure(f"{slot}: no prediction for {missing[:3]}")
    return preds


# ----------------------------------------------------------------------------
# Test tensors (drawn here, never written to disk)
# ----------------------------------------------------------------------------


def _rng(seed: int, *keys: int) -> np.random.Generator:
    return np.random.default_rng([seed, *keys])


def draw(shape: str, sigma: float, n: int, rng: np.random.Generator) -> np.ndarray:
    if shape == "normal":
        return rng.normal(0.0, sigma, n)
    if shape == "laplace":
        x = rng.laplace(0.0, 1.0, n)
    elif shape.startswith("student_t_df"):
        x = rng.standard_t(float(shape[len("student_t_df"):]), n)
    elif shape == "centered_lognormal":
        x = rng.lognormal(0.0, 0.75, n)
    elif shape == "centered_gamma_k2":
        x = rng.gamma(2.0, 1.0, n)
    elif shape == "logistic":
        x = rng.logistic(0.0, 1.0, n)
    elif shape.startswith("gaussian_mixture_"):
        # gaussian_mixture_<p>pct_x<k>: N(0,1) with probability 1-p, N(0,k^2) with probability p
        p_str, k_str = shape[len("gaussian_mixture_"):].split("pct_x")
        wide = rng.random(n) < float(p_str) / 100.0
        x = rng.standard_normal(n) * np.where(wide, float(k_str), 1.0)
    else:
        raise ValueError(shape)
    x = x - x.mean()
    return x / x.std() * sigma


class TensorResult:
    """Per-quantizer MSE and zero-scale block counts for one tensor and block size."""

    __slots__ = ("mse", "zero_blocks", "nonzero_blocks", "errors")

    def __init__(self, mse, zero_blocks, nonzero_blocks, errors=None):
        self.mse = mse
        self.zero_blocks = zero_blocks
        self.nonzero_blocks = nonzero_blocks
        self.errors = errors


def quantize_tensor(x: np.ndarray, bs: int, quantizers: dict, keep_errors: bool = False) -> dict:
    blocks = x.reshape(-1, bs)
    absmax = np.max(np.abs(blocks), axis=1)
    tensor_absmax = float(absmax.max())
    out = {}
    nonzero = absmax > 0.0
    for name, q in quantizers.items():
        scales = q.scales(absmax, bs, tensor_absmax)
        err = (blocks - dequantize(blocks, scales)) ** 2
        out[name] = TensorResult(
            float(err.mean()),
            int(np.count_nonzero(nonzero & (scales == 0.0))),
            int(np.count_nonzero(nonzero)),
            err if keep_errors else None,
        )
    out["_zero_output"] = TensorResult(float(np.mean(blocks**2)), int(np.count_nonzero(nonzero)), int(np.count_nonzero(nonzero)))
    return out


# ----------------------------------------------------------------------------
# Experiments
# ----------------------------------------------------------------------------


def _mean(values) -> float:
    values = list(values)
    return float(sum(values) / len(values))


def run_normal(seed: int, quantizers: dict) -> dict:
    parent_idx = int(np.argmin([abs(s - PARENT_BLOCK_SIGMA) for s in NORMAL_SIGMAS]))
    mse = {}  # (name, sigma_idx, bs) -> mse
    parent_fraction = {}
    for i, sigma in enumerate(NORMAL_SIGMAS):
        x = draw("normal", sigma, NORMAL_NUM_VALUES, _rng(seed, 1, i))
        per_bs = {}
        for bs in BLOCK_SIZES:
            res = quantize_tensor(x, bs, quantizers, keep_errors=(i == parent_idx and bs in (8, 16)))
            per_bs[bs] = res
            for name, r in res.items():
                mse[(name, i, bs)] = r.mse
        if i == parent_idx:
            for name in quantizers:
                e8 = per_bs[8][name].errors.reshape(-1, 16).mean(axis=1)
                e16 = per_bs[16][name].errors.reshape(-1, 16).mean(axis=1)
                parent_fraction[name] = float(np.mean(e8 > e16))
    return {"mse": mse, "parent_fraction": parent_fraction}


def normal_metrics(raw: dict, name: str) -> dict:
    mse = raw["mse"]
    idx = range(len(NORMAL_SIGMAS))
    m = {}
    for bs in BLOCK_SIZES:
        m[f"mse{bs}_over_bf16_scales"] = _mean(mse[(name, i, bs)] / mse[("bf16_scales", i, bs)] for i in idx)
    inverted = [mse[(name, i, 8)] > mse[(name, i, 16)] for i in idx]
    m["inversion_rate"] = _mean(float(v) for v in inverted)
    m["monotonicity_violation_rate"] = _mean(
        (float(mse[(name, i, 8)] > mse[(name, i, 16)]) + float(mse[(name, i, 16)] > mse[(name, i, 32)])) / 2.0
        for i in idx
    )
    m["crossover_sigma_8_vs_16"] = max([NORMAL_SIGMAS[i] for i in idx if inverted[i]], default=0.0)
    m["mse_ratio_bs8_over_bs16"] = _mean(mse[(name, i, 8)] / mse[(name, i, 16)] for i in idx)
    m["fraction_parent_blocks_inverted"] = raw["parent_fraction"][name]
    return m


def normal_worst(raw: dict) -> dict:
    """Worst value of every metric: the all-zero output (MSE can never exceed it) and full inversion."""

    m = {}
    mse = raw["mse"]
    idx = range(len(NORMAL_SIGMAS))
    for bs in BLOCK_SIZES:
        m[f"mse{bs}_over_bf16_scales"] = _mean(mse[("_zero_output", i, bs)] / mse[("bf16_scales", i, bs)] for i in idx)
    m.update(
        {
            "inversion_rate": 1.0,
            "monotonicity_violation_rate": 1.0,
            "crossover_sigma_8_vs_16": float(max(NORMAL_SIGMAS)),
            "mse_ratio_bs8_over_bs16": 1.0,
            "fraction_parent_blocks_inverted": 1.0,
        }
    )
    return m


def run_robustness(seed: int, quantizers: dict) -> dict:
    mse = {}
    for d, dist in enumerate(ROBUST_DISTRIBUTIONS):
        for j, sigma in enumerate(ROBUST_SIGMAS):
            x = draw(dist, sigma, ROBUST_NUM_VALUES, _rng(seed, 2, d, j))
            for bs in ROBUST_BLOCK_SIZES:
                for name, r in quantize_tensor(x, bs, quantizers).items():
                    mse[(name, d, j, bs)] = r.mse
    return {"mse": mse}


def _robust_settings():
    return [(d, j) for d in range(len(ROBUST_DISTRIBUTIONS)) for j in range(len(ROBUST_SIGMAS))]


def robustness_metrics(raw: dict, name: str) -> dict:
    mse = raw["mse"]
    st = _robust_settings()
    return {
        "mean_mse8_over_bf16_scales": _mean(mse[(name, d, j, 8)] / mse[("bf16_scales", d, j, 8)] for d, j in st),
        "mean_mse16_over_bf16_scales": _mean(mse[(name, d, j, 16)] / mse[("bf16_scales", d, j, 16)] for d, j in st),
        "inversion_rate": _mean(float(mse[(name, d, j, 8)] > mse[(name, d, j, 16)]) for d, j in st),
        "mean_mse8_over_ue4m3": _mean(mse[(name, d, j, 8)] / mse[("ue4m3", d, j, 8)] for d, j in st),
        "mean_mse_ratio_bs8_over_bs16": _mean(mse[(name, d, j, 8)] / mse[(name, d, j, 16)] for d, j in st),
    }


def robustness_worst(raw: dict) -> dict:
    m = robustness_metrics(raw, "_zero_output")
    m["inversion_rate"] = 1.0
    m["mean_mse_ratio_bs8_over_bs16"] = 1.0
    return m


def run_range(seed: int, quantizers: dict) -> dict:
    mse, zero, nonzero = {}, {}, {}
    for s, shape in enumerate(RANGE_SHAPES):
        for j, log_sigma in enumerate(RANGE_LOG10_SIGMAS):
            x = draw(shape, 10.0**log_sigma, RANGE_NUM_VALUES, _rng(seed, 3, s, j))
            for bs in RANGE_BLOCK_SIZES:
                for name, r in quantize_tensor(x, bs, quantizers).items():
                    mse[(name, s, j, bs)] = r.mse
                    zero[name] = zero.get(name, 0) + r.zero_blocks
                    nonzero[name] = nonzero.get(name, 0) + r.nonzero_blocks
    return {"mse": mse, "zero": zero, "nonzero": nonzero}


def _range_settings():
    return [
        (s, j, bs) for s in range(len(RANGE_SHAPES)) for j in range(len(RANGE_LOG10_SIGMAS)) for bs in RANGE_BLOCK_SIZES
    ]


def range_metrics(raw: dict, name: str, quantizer: Quantizer | None) -> dict:
    mse = raw["mse"]
    ratios = [mse[(name, s, j, bs)] / mse[("bf16_scales", s, j, bs)] for s, j, bs in _range_settings()]
    m = {
        "zero_scale_block_fraction": raw["zero"][name] / raw["nonzero"][name],
        "mean_log2_mse_over_bf16": _mean(math.log2(r) for r in ratios),
        "worst_mse_over_bf16": float(max(ratios)),
    }
    if quantizer is not None:
        m.update(quantizer.diagnostics())
    return m


def range_worst(raw: dict) -> dict:
    m = range_metrics(raw, "_zero_output", None)
    m.update(
        {
            "zero_scale_block_fraction": 1.0,
            "min_nonzero_scale": 1.0,
            "scale_mantissa_bits": 52.0,
            "requires_global_scale": 1.0,
        }
    )
    return m


def simulate_theory(seed: int, settings: list[dict]) -> dict:
    sims = {}
    bf16 = Quantizer("bf16_scales", "bf16")
    for k, item in enumerate(settings):
        bs = item["block_size"]
        table = np.concatenate(([0.0], np.asarray(item["scale_levels"], dtype=np.float64)))
        rule = rtn_rule(table)
        x = draw("normal", item["sigma"], THEORY_NUM_VALUES, _rng(seed, 4, k))
        blocks = x.reshape(-1, bs)
        absmax = np.max(np.abs(blocks), axis=1)
        scales = rule(absmax)
        err = (blocks - dequantize(blocks, scales)) ** 2
        total = float(err.sum())
        zero_mask = scales == 0.0
        zero_part = float(err[zero_mask].sum())
        arg = np.argmax(np.abs(blocks), axis=1)
        max_err = err[np.arange(blocks.shape[0]), arg]
        xmax_part = float(max_err[~zero_mask].sum())
        bf16_err = (blocks - dequantize(blocks, bf16.scales(absmax, bs, 0.0))) ** 2
        sims[item["id"]] = {
            "mse": total / err.size,
            "share_xmax": xmax_part / total,
            "share_zero_scale": zero_part / total,
            "bf16_mse": float(bf16_err.mean()),
        }
    return sims


def theory_metrics(preds: dict, sims: dict) -> dict:
    rel, xmax_err, zero_err = [], [], []
    for sid, sim in sims.items():
        p = preds[sid]
        rel.append(abs(p["mse_total"] - sim["mse"]) / sim["mse"])
        total = p["mse_total"]
        p_xmax = p["mse_xmax"] / total if total > 0.0 else 0.0
        p_zero = p["mse_zero_scale"] / total if total > 0.0 else 0.0
        xmax_err.append(abs(p_xmax - sim["share_xmax"]))
        zero_err.append(abs(p_zero - sim["share_zero_scale"]))
    return {
        "theory_settings_outside_tolerance": _mean(float(r > THEORY_TOLERANCE) for r in rel),
        "mean_theory_to_simulation_relative_error": _mean(rel),
        "max_theory_to_simulation_relative_error": float(max(rel)),
        "mean_xmax_share_abs_error": _mean(xmax_err),
        "mean_zero_scale_share_abs_error": _mean(zero_err),
    }


def theory_worst() -> dict:
    return {
        "theory_settings_outside_tolerance": 1.0,
        "mean_theory_to_simulation_relative_error": 1.0,
        "max_theory_to_simulation_relative_error": 1.0,
        "mean_xmax_share_abs_error": 1.0,
        "mean_zero_scale_share_abs_error": 1.0,
    }


# ----------------------------------------------------------------------------


def evaluate(seed: int) -> dict:
    failures: list[str] = []
    proposed_quantizers: dict = {}
    theory_preds: dict = {}
    settings = theory_settings()
    with tempfile.TemporaryDirectory(prefix=f"msx_{SLICE}_") as tmp:
        workdir = Path(tmp)
        for slot in QUANTIZER_SLOTS:
            try:
                proposed_quantizers[slot] = load_quantizer_spec(slot, workdir)
            except MethodFailure as exc:
                failures.append(str(exc))
            except Exception as exc:  # noqa: BLE001 - any failure is a failed run
                failures.append(f"{slot}: {type(exc).__name__}: {exc}")
        for slot in THEORY_SLOTS:
            try:
                theory_preds[slot] = load_theory_predictions(slot, settings, workdir)
            except MethodFailure as exc:
                failures.append(str(exc))
            except Exception as exc:  # noqa: BLE001
                failures.append(f"{slot}: {type(exc).__name__}: {exc}")
    failed = bool(failures)

    quantizers = baseline_quantizers()
    if not failed:
        quantizers.update(proposed_quantizers)

    normal_raw = run_normal(seed, quantizers)
    robust_raw = run_robustness(seed, quantizers)
    range_raw = run_range(seed, quantizers)
    sims = simulate_theory(seed, settings)  # built only after the method returned

    experiments = {name: {"results": {}} for name in EXPERIMENT_ROWS}
    for row in EXPERIMENT_ROWS["normal_mse_crossover"]:
        experiments["normal_mse_crossover"]["results"][row] = (
            normal_worst(normal_raw) if (failed and row in PROPOSED_ROWS) else normal_metrics(normal_raw, row)
        )
    for row in EXPERIMENT_ROWS["ideal_distribution_robustness"]:
        experiments["ideal_distribution_robustness"]["results"][row] = (
            robustness_worst(robust_raw)
            if (failed and row in PROPOSED_ROWS)
            else robustness_metrics(robust_raw, row)
        )
    for row in EXPERIMENT_ROWS["scale_range_mitigation"]:
        experiments["scale_range_mitigation"]["results"][row] = (
            range_worst(range_raw)
            if (failed and row in PROPOSED_ROWS)
            else range_metrics(range_raw, row, quantizers[row])
        )
    bf16_preds = {
        sid: {"mse_total": s["bf16_mse"], "mse_not_xmax": s["bf16_mse"], "mse_xmax": 0.0, "mse_zero_scale": 0.0}
        for sid, s in sims.items()
    }
    experiments["theory_decomposition_alignment"]["results"]["bf16_scales"] = theory_metrics(bf16_preds, sims)
    for slot in THEORY_SLOTS:
        experiments["theory_decomposition_alignment"]["results"][slot] = (
            theory_worst() if failed else theory_metrics(theory_preds[slot], sims)
        )

    return {
        "_metadata": {
            "slice": SLICE,
            "run_status": "failed" if failed else "ok",
            "failures": failures,
            "block_sizes": list(BLOCK_SIZES),
            "normal_sigmas": [round(s, 8) for s in NORMAL_SIGMAS],
            "robustness_distributions": list(ROBUST_DISTRIBUTIONS),
            "robustness_sigmas": list(ROBUST_SIGMAS),
            "range_shapes": list(RANGE_SHAPES),
            "range_log10_sigmas": list(RANGE_LOG10_SIGMAS),
            "theory_settings": len(settings),
            "theory_tolerance": THEORY_TOLERANCE,
        },
        "experiments": experiments,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(WORKSPACE / "scoring" / "scores_train.json"))
    parser.add_argument("--seed", type=int, default=SEED, help="diagnostics only; the graded run uses the default")
    args = parser.parse_args()
    out = Path(args.output)
    if out.exists():
        out.unlink()
    try:
        scores = evaluate(args.seed)
    except Exception:  # evaluator bug: leave no stale file behind
        traceback.print_exc()
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2, sort_keys=True))
    status = scores["_metadata"]["run_status"]
    print(f"wrote {out} (run_status={status})")
    for reason in scores["_metadata"]["failures"]:
        print(f"  method failure: {reason[:500]}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
