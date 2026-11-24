"""Analytical MSE decomposition for FP4 microscaling with quantized scales.

This follows the paper's Appendix F structure for a zero-mean Normal tensor:
the total reconstruction MSE is split into non-maximum element error,
maximum-element error from scale rounding, and the all-zero scale bin.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import erf, exp, isinf, pi, sqrt

import numpy as np

from microscaling_quant import FP4_E2M1_LEVELS, FP4_E2M1_MAX, ScaleFormat, quantize_fp4_e2m1


SQRT2 = sqrt(2.0)
INV_SQRT_2PI = 1.0 / sqrt(2.0 * pi)
FP4_E2M1_EDGES = np.concatenate(
    (
        [FP4_E2M1_LEVELS[0]],
        (FP4_E2M1_LEVELS[1:] + FP4_E2M1_LEVELS[:-1]) / 2.0,
        [FP4_E2M1_LEVELS[-1]],
    )
).astype(np.float64)


@dataclass(frozen=True)
class TheoryContributions:
    sigma: float
    block_size: int
    scale_format: str
    not_xmax: float
    xmax: float
    zero_scale: float

    @property
    def total(self) -> float:
        return self.not_xmax + self.xmax + self.zero_scale

    def to_dict(self) -> dict[str, float | str]:
        total = self.total
        return {
            "sigma": self.sigma,
            "block_size": float(self.block_size),
            "scale_format": self.scale_format,
            "mse_theory": total,
            "mse_not_xmax": self.not_xmax,
            "mse_xmax": self.xmax,
            "mse_zero_scale": self.zero_scale,
            "share_not_xmax": self.not_xmax / total if total else 0.0,
            "share_xmax": self.xmax / total if total else 0.0,
            "share_zero_scale": self.zero_scale / total if total else 0.0,
        }


def _phi_scalar(x: float) -> float:
    return INV_SQRT_2PI * exp(-0.5 * x * x)


def _phi(x: np.ndarray) -> np.ndarray:
    return INV_SQRT_2PI * np.exp(-0.5 * x * x)


def _Phi_scalar(x: float) -> float:
    return 0.5 * (1.0 + erf(x / SQRT2))


def _Phi(x: np.ndarray) -> np.ndarray:
    return np.array([_Phi_scalar(float(v)) for v in np.ravel(x)], dtype=np.float64).reshape(x.shape)


def _xmax_cdf(theta: float, sigma: float, block_size: int) -> float:
    if theta <= 0.0:
        return 0.0
    return max(0.0, min(1.0, (2.0 * _Phi_scalar(theta / sigma) - 1.0) ** block_size))


def _xmax_pdf(x: np.ndarray, sigma: float, block_size: int) -> np.ndarray:
    z = x / sigma
    half_cdf = np.maximum(2.0 * _Phi(z) - 1.0, 0.0)
    return 2.0 * block_size / sigma * np.power(half_cdf, block_size - 1) * _phi(z)


def _normal_bin_square_integral(v: float, w: float, center: float) -> float:
    Phi_delta = _Phi_scalar(w) - _Phi_scalar(v)
    first_moment = _phi_scalar(v) - _phi_scalar(w)
    second_moment = Phi_delta + v * _phi_scalar(v) - w * _phi_scalar(w)
    return second_moment - 2.0 * center * first_moment + center * center * Phi_delta


def _scale_edges(scale_format: ScaleFormat) -> np.ndarray:
    levels = scale_format.levels
    return np.concatenate(([levels[0] / 2.0], (levels[1:] + levels[:-1]) / 2.0, [np.inf]))


def _zero_scale_error(zero_scale_edge: float, sigma: float, block_size: int) -> float:
    alpha_x = FP4_E2M1_MAX * zero_scale_edge / sigma
    prob_one = 2.0 * _Phi_scalar(alpha_x) - 1.0
    if prob_one <= 0.0:
        return 0.0
    prob_block = prob_one**block_size
    conditional_second_moment = sigma * sigma * (1.0 - (2.0 * alpha_x * _phi_scalar(alpha_x)) / prob_one)
    return prob_block * conditional_second_moment


def _not_xmax_error(scale: float, sigma: float, block_size: int) -> float:
    alpha = scale / sigma
    norm_const = _Phi_scalar(FP4_E2M1_MAX * alpha) - _Phi_scalar(-FP4_E2M1_MAX * alpha)
    if norm_const <= 0.0:
        return 0.0

    total = 0.0
    for q, left, right in zip(FP4_E2M1_LEVELS, FP4_E2M1_EDGES[:-1], FP4_E2M1_EDGES[1:]):
        total += _normal_bin_square_integral(float(left * alpha), float(right * alpha), float(q * alpha))
    return sigma * sigma / norm_const * total * (block_size - 1) / block_size


def _xmax_error(
    scale: float,
    left_scale_edge: float,
    right_scale_edge: float,
    sigma: float,
    block_size: int,
    *,
    grid_points: int,
) -> float:
    lower = FP4_E2M1_MAX * left_scale_edge
    if isinf(right_scale_edge):
        # The tail mass above this point is negligible for the narrow sigma
        # range used by this benchmark, but keep the final bin finite.
        upper = max(lower + 8.0 * sigma, 12.0 * sigma)
    else:
        upper = FP4_E2M1_MAX * right_scale_edge
    if upper <= lower:
        return 0.0

    xs = np.linspace(lower, upper, grid_points, dtype=np.float64)
    scaled = xs / scale
    reconstructed = quantize_fp4_e2m1(scaled) * scale
    integrand = np.square(reconstructed - xs) * _xmax_pdf(xs, sigma, block_size)
    return float(np.trapezoid(integrand, xs) / block_size)


def quantized_scale_theory_mse(
    sigma: float,
    block_size: int,
    scale_format: ScaleFormat,
    *,
    probability_cutoff: float = 1e-13,
    grid_points: int = 65,
) -> TheoryContributions:
    """Compute the paper's FP8-scale MSE decomposition for one setting."""

    if not scale_format.quantized:
        raise ValueError("the Appendix F decomposition applies to quantized scale formats")
    return quantized_scale_theory_mse_from_levels(
        sigma,
        block_size,
        scale_format.levels,
        name=scale_format.name,
        probability_cutoff=probability_cutoff,
        grid_points=grid_points,
    )


def quantized_scale_theory_mse_from_levels(
    sigma: float,
    block_size: int,
    positive_levels,
    *,
    name: str = "custom",
    probability_cutoff: float = 1e-13,
    grid_points: int = 65,
) -> TheoryContributions:
    """Appendix F decomposition for an arbitrary sorted set of positive scale levels.

    `positive_levels` are the nonzero representable scale values; the zero scale
    bin [0, levels[0]/2) is handled by the zero-scale term (eq. 9).
    """

    levels = np.unique(np.asarray(positive_levels, dtype=np.float64))
    levels = levels[levels > 0.0]
    if levels.size == 0:
        raise ValueError("need at least one positive scale level")
    edges = np.concatenate(([levels[0] / 2.0], (levels[1:] + levels[:-1]) / 2.0, [np.inf]))
    not_xmax = 0.0
    xmax = 0.0

    for scale, left, right in zip(levels, edges[:-1], edges[1:]):
        lower_x = FP4_E2M1_MAX * float(left)
        upper_x = np.inf if isinf(float(right)) else FP4_E2M1_MAX * float(right)
        p_scale = 1.0 - _xmax_cdf(lower_x, sigma, block_size) if isinf(float(right)) else (
            _xmax_cdf(upper_x, sigma, block_size) - _xmax_cdf(lower_x, sigma, block_size)
        )
        if p_scale < probability_cutoff:
            continue
        not_xmax += p_scale * _not_xmax_error(float(scale), sigma, block_size)
        xmax += _xmax_error(
            float(scale),
            float(left),
            float(right),
            sigma,
            block_size,
            grid_points=grid_points,
        )

    zero_scale = _zero_scale_error(float(edges[0]), sigma, block_size)
    return TheoryContributions(
        sigma=sigma,
        block_size=block_size,
        scale_format=name,
        not_xmax=float(not_xmax),
        xmax=float(xmax),
        zero_scale=float(zero_scale),
    )
