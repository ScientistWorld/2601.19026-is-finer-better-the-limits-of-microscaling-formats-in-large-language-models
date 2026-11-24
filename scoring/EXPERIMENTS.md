# Experiment Overview

Every experiment is computed by the evaluators on tensors they draw themselves; the
method only supplies a quantizer description (and, for the last experiment, analytical
predictions). Baseline rows are computed by the evaluators on the same tensors.

## normal_mse_crossover

Narrow zero-mean Normal tensors at several standard deviations, quantized with block sizes
8, 16 and 32. Establishes how close the quantizer's reconstruction error comes to a
high-precision-scale reference, and whether a finer block size ever becomes worse than a
coarser one (the failure mode this paper is about).

## ideal_distribution_robustness

The same question on narrow tensors with non-Normal shapes (heavy tails, skew, outlier
mixtures). The visible and hidden slices use different distribution families, so this
checks that a quantizer is not tuned to one shape.

## scale_range_mitigation

Tensors whose spread ranges over more than six orders of magnitude, from extremely narrow
to wide and outlier-heavy. Establishes whether a compact scale keeps every block
representable (no block whose scale underflows to zero) and keeps the error close to the
high-precision reference across the whole range, within the 8-bit, 3-mantissa-bit,
no-global-scaling constraints.

## theory_decomposition_alignment

An analytical model must predict the expected reconstruction error of this kind of
quantizer on Normal tensors, for settings it is handed (spread, block size, scale levels),
and split it into its sources. The evaluator simulates the same settings afterwards. Ranked
as a tolerance check (fraction of settings off by more than 20%); the raw relative error is
reported.
