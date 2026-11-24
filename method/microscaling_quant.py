"""Microscaling FP4 quantization utilities from Fasoli et al. 2026.

The paper studies block-wise FP4 E2M1 elements with a shared scale per block.
This module implements that actual computation for controlled tensor
experiments: derive a block absmax scale, optionally quantize the scale to an
unsigned FP format, quantize elements to FP4 E2M1 levels, and dequantize.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


FP4_E2M1_LEVELS = np.array(
    [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
    dtype=np.float64,
)
FP4_E2M1_MAX = 6.0


@dataclass(frozen=True)
class ScaleFormat:
    name: str
    exponent_bits: int | None
    mantissa_bits: int | None
    quantized: bool = True

    @property
    def levels(self) -> np.ndarray:
        if not self.quantized:
            return np.array([], dtype=np.float64)
        return positive_unsigned_fp_levels(self.exponent_bits, self.mantissa_bits)

    @property
    def min_nonzero(self) -> float:
        levels = self.levels
        return float(levels[0]) if len(levels) else 0.0


BF16_SCALES = ScaleFormat("bf16", None, None, quantized=False)
UE4M3_SCALES = ScaleFormat("ue4m3", 4, 3, quantized=True)
UE5M3_SCALES = ScaleFormat("ue5m3", 5, 3, quantized=True)


def positive_unsigned_fp_levels(exponent_bits: int, mantissa_bits: int) -> np.ndarray:
    """Return positive nonzero values for unsigned FP E{e}M{m}.

    This mirrors the paper's scale-level construction: subnormals use exponent
    1-bias, normals use exponent code 1..2**e-1, and the all-ones/all-ones
    terminal value is skipped as the Inf/NaN encoding.
    """

    bias = 2 ** (exponent_bits - 1) - 1
    levels: list[float] = []
    for i in range(2**mantissa_bits):
        levels.append((i + 1) / 2**mantissa_bits * 2 ** (1 - bias))
    for exp_code in range(1, 2**exponent_bits):
        for mant_code in range(2**mantissa_bits):
            if exp_code == 2**exponent_bits - 1 and mant_code == 2**mantissa_bits - 1:
                continue
            levels.append(2 ** (exp_code - bias) * (1.0 + mant_code / 2**mantissa_bits))
    return np.array(levels, dtype=np.float64)


def _nearest_levels(values: np.ndarray, levels: np.ndarray) -> np.ndarray:
    flat = values.reshape(-1)
    idx = np.searchsorted(levels, flat)
    idx = np.clip(idx, 1, len(levels) - 1)
    left = levels[idx - 1]
    right = levels[idx]
    chosen = np.where(np.abs(flat - left) <= np.abs(right - flat), left, right)
    return chosen.reshape(values.shape)


def quantize_fp4_e2m1(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, FP4_E2M1_LEVELS[0], FP4_E2M1_LEVELS[-1])
    return _nearest_levels(clipped.astype(np.float64, copy=False), FP4_E2M1_LEVELS)


def quantize_scales(scales: np.ndarray, scale_format: ScaleFormat) -> np.ndarray:
    scales = np.maximum(scales.astype(np.float64, copy=False), 0.0)
    if not scale_format.quantized:
        return scales

    levels = scale_format.levels
    extended_levels = np.concatenate(([0.0], levels))
    return _nearest_levels(scales, extended_levels)


def microscale_quantize(
    values: np.ndarray,
    block_size: int,
    scale_format: ScaleFormat,
    *,
    per_tensor_scale: bool = False,
) -> np.ndarray:
    """Quantize/dequantize a 1-D tensor with block-wise FP4 microscaling."""

    x = values.astype(np.float64, copy=False).reshape(-1)
    pad = (-len(x)) % block_size
    if pad:
        x_work = np.pad(x, (0, pad), mode="constant")
    else:
        x_work = x

    undo_global = 1.0
    if per_tensor_scale:
        max_abs = float(np.max(np.abs(x_work)))
        if max_abs > 0.0:
            max_scale = float(scale_format.levels[-1])
            global_scale = FP4_E2M1_MAX * max_scale / max_abs
            x_work = x_work * global_scale
            undo_global = global_scale

    blocks = x_work.reshape(-1, block_size)
    raw_scales = np.max(np.abs(blocks), axis=1) / FP4_E2M1_MAX
    scales = quantize_scales(raw_scales, scale_format)
    scaled = np.zeros_like(blocks)
    np.divide(blocks, scales[:, None], out=scaled, where=scales[:, None] != 0.0)
    q = quantize_fp4_e2m1(scaled)
    dequant = q * scales[:, None]

    out = dequant.reshape(-1)[: len(x)]
    if per_tensor_scale and undo_global != 0.0:
        out = out / undo_global
    return out


def mse(original: np.ndarray, dequantized: np.ndarray) -> float:
    diff = original.astype(np.float64) - dequantized.astype(np.float64)
    return float(np.mean(diff * diff))


def per_parent_block_mse(original: np.ndarray, dequantized: np.ndarray, parent_block: int) -> np.ndarray:
    usable = (len(original) // parent_block) * parent_block
    x = original[:usable].reshape(-1, parent_block)
    y = dequantized[:usable].reshape(-1, parent_block)
    return np.mean((x - y) ** 2, axis=1)


# --- Declarative quantizer spec (the interface the evaluators call) ---------
#
# A microscaling quantizer in the paper's formulation is fully described by
#   * the scale code table: the decoded value of every 8-bit scale code, and
#   * the scale-generation rule s = Q_scale(x_max / C): a fixed mapping from a
#     block's absolute maximum to a scale code (per block size).
# Elements are then rounded to the nearest FP4 E2M1 level of x / s.


def scale_code_table(scale_format: ScaleFormat) -> np.ndarray:
    """Decoded value of every scale code: 0 followed by the distinct positive levels."""

    if not scale_format.quantized:
        raise ValueError("an unquantized scale has no code table")
    return np.concatenate(([0.0], np.unique(scale_format.levels)))


def round_to_nearest_rule(table: np.ndarray, elem_max: float = FP4_E2M1_MAX) -> dict:
    """Absmax -> code rule equivalent to round-to-nearest of absmax / elem_max.

    A block with absmax a gets code k = codes[searchsorted(breakpoints, a, 'left')],
    so a block exactly on a midpoint takes the lower code, as `_nearest_levels` does.
    """

    table = np.asarray(table, dtype=np.float64)
    breakpoints = elem_max * (table[1:] + table[:-1]) / 2.0
    return {
        "breakpoints": [float(b) for b in breakpoints],
        "codes": list(range(len(table))),
    }


def quantizer_spec(scale_format: ScaleFormat, block_sizes=(2, 4, 8, 16, 32, 64, 128, 256)) -> dict:
    table = scale_code_table(scale_format)
    rule = round_to_nearest_rule(table)
    return {
        "scale_table": [float(v) for v in table],
        "scale_rule": {str(bs): rule for bs in block_sizes},
    }
