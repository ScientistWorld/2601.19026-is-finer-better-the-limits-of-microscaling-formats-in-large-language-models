#!/usr/bin/env python3
"""Fast implementation checks for the microscaling reproduction."""

from __future__ import annotations

import numpy as np

from microscaling_quant import UE4M3_SCALES, UE5M3_SCALES, quantize_scales


def main() -> None:
    for scale_format in [UE4M3_SCALES, UE5M3_SCALES]:
        levels = scale_format.levels
        rounded = quantize_scales(np.array([0.0, levels[0] * 0.49, levels[0], levels[1]]), scale_format)
        assert rounded[0] == 0.0
        assert rounded[1] == 0.0
        assert rounded[2] == levels[0], f"{scale_format.name} lowest nonzero scale rounded to zero"
        assert rounded[3] == levels[1], f"{scale_format.name} second scale did not round to itself"
    print("microscaling sanity checks passed")


if __name__ == "__main__":
    main()
