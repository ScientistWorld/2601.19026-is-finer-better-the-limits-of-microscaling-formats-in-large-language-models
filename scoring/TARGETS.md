# Evaluation Targets

## Primary: normal_mse_crossover

Tests whether a candidate quantization system avoids the narrow-distribution block-size inversion measured in the paper.
- **Metric**: `inversion_present` (lower is better)
- **Metric**: `mse_ratio_bs8_over_bs16` (lower is better)
- **Run**: `bash scripts/evaluate.sh outputs/microscaling_results.json`

## Constraint: scale_range_mitigation

Tests whether the improvement is achieved within the compact scale-format constraints emphasized by the paper, rather than by using a larger or more expensive scale representation.
- **Metric**: `scale_floor_over_primary_sigma` (lower is better)
- **Metric**: `scale_bits` (lower is better)
- **Metric**: `scale_mantissa_bits` (lower is better)
- **Metric**: `requires_global_scale` (lower is better)
- **Run**: `bash scripts/evaluate.sh outputs/microscaling_results.json`

## Additional Setting: ideal_distribution_robustness

Tests whether the narrow-distribution anomaly and UE5M3 mitigation persist beyond a single Normal distribution.
- **Metric**: `inversion_rate` (lower is better for proposed methods)
- **Metric**: `mean_mse_ratio_bs8_over_bs16` (lower is better)
- **Metric**: `mean_mse8_over_ue4m3` (lower is better)
- **Run**: `bash scripts/evaluate.sh outputs/microscaling_results.json`

## Secondary Claim: theory_decomposition_alignment

Tests whether the analytical MSE decomposition agrees with direct Normal-tensor simulation and exposes the paper's three error sources.
- **Metric**: `mean_theory_to_simulation_relative_error` (lower is better)
- **Metric**: `max_zero_scale_share` (higher confirms zero-scale dominance at ultra-narrow settings)
- **Metric**: `mean_xmax_share_gap_bs8_minus_bs16` (higher confirms maximum-element scale error grows at finer blocks)
- **Run**: `bash scripts/evaluate.sh outputs/microscaling_results.json`
