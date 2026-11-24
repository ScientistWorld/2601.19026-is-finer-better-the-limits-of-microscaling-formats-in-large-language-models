#!/usr/bin/env python3
"""Fast implementation checks for the microscaling reproduction."""

from __future__ import annotations

import numpy as np

from microscaling_quant import (
    UE4M3_SCALES,
    UE5M3_SCALES,
    quantize_scales,
    quantizer_spec,
    scale_code_table,
)


def _mantissa_bits(value: float) -> int:
    import math

    frac, _ = math.frexp(value)
    k = int(frac * 2**53)
    return 52 - ((k & -k).bit_length() - 1)


def main() -> None:
    for scale_format in [UE4M3_SCALES, UE5M3_SCALES]:
        levels = scale_format.levels
        rounded = quantize_scales(np.array([0.0, levels[0] * 0.49, levels[0], levels[1]]), scale_format)
        assert rounded[0] == 0.0
        assert rounded[1] == 0.0
        assert rounded[2] == levels[0], f"{scale_format.name} lowest nonzero scale rounded to zero"
        assert rounded[3] == levels[1], f"{scale_format.name} second scale did not round to itself"

    # The declarative spec handed to the evaluators reproduces round-to-nearest(absmax / 6).
    rng = np.random.default_rng(0)
    for scale_format, n_codes, s_min in [(UE4M3_SCALES, 127, 2.0**-9), (UE5M3_SCALES, 255, 2.0**-17)]:
        table = scale_code_table(scale_format)
        assert len(table) == n_codes and table[0] == 0.0 and table[1] == s_min, scale_format.name
        assert max(_mantissa_bits(float(v)) for v in table[1:]) == 3
        spec = quantizer_spec(scale_format)
        rule = spec["scale_rule"]["8"]
        absmax = np.exp(rng.uniform(np.log(1e-7), np.log(1e4), 200000))
        via_rule = np.asarray(spec["scale_table"])[
            np.asarray(rule["codes"])[np.searchsorted(np.asarray(rule["breakpoints"]), absmax, side="left")]
        ]
        direct = quantize_scales(absmax / 6.0, scale_format)
        assert np.mean(via_rule == direct) > 0.9999, scale_format.name
    print("microscaling sanity checks passed")


if __name__ == "__main__":
    main()
