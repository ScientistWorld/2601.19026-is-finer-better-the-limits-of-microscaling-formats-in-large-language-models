# Evaluation Targets

## Primary: normal_mse_crossover

Tests whether a candidate quantization system avoids the narrow-distribution block-size inversion measured in the paper.
- **Metric**: `inversion_present` (lower is better)
- **Metric**: `mse_ratio_bs8_over_bs16` (lower is better)
- **Run**: `bash scripts/evaluate.sh outputs/microscaling_results.json`

## Constraint: scale_range_mitigation

Tests whether the improvement is achieved within the compact scale-format constraints emphasized by the paper, rather than by using a larger or more expensive scale representation.
- **Metric**: `scale_bits` (lower is better)
- **Metric**: `scale_mantissa_bits` (lower is better)
- **Metric**: `requires_global_scale` (lower is better)
- **Run**: `bash scripts/evaluate.sh outputs/microscaling_results.json`
