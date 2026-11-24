# Evaluation Targets

All targets are computed by `bash scripts/evaluate_train.sh` (visible slice, also
`bash scripts/evaluate.sh`) and the hidden `bash scripts/evaluate_test.sh`; rows are the
method slots `ue5m3` (quantizer) and `ue4m3_theory` (analytical model) plus baselines
computed by the evaluator. Lower is better for every metric below.

## Primary: normal_mse_crossover

Reconstruction error on narrow Normal tensors and absence of block-size inversion.
- **Metric**: `mse8_over_bf16_scales` (primary), `mse16_over_bf16_scales`, `mse32_over_bf16_scales`
- **Metric**: `inversion_rate`, `monotonicity_violation_rate`
- Reported only: `crossover_sigma_8_vs_16`, `mse_ratio_bs8_over_bs16`, `fraction_parent_blocks_inverted`

## Constraint and range: scale_range_mitigation

Whether the compact scale covers tensors from extremely narrow to outlier-heavy without
underflow, within the hard format constraints (at most 256 scale codes, at most 3 mantissa
bits, scale from block maximum only, no global scale; a violation fails the run).
- **Metric**: `zero_scale_block_fraction` (primary), `mean_log2_mse_over_bf16`, `worst_mse_over_bf16`
- Reported only: `min_nonzero_scale`, `scale_mantissa_bits`, `requires_global_scale`

## Additional setting: ideal_distribution_robustness

Reconstruction error and inversion on narrow non-Normal tensors, held-out shapes on the test slice.
- **Metric**: `mean_mse8_over_bf16_scales` (primary), `mean_mse16_over_bf16_scales`, `inversion_rate`
- Reported only: `mean_mse8_over_ue4m3`, `mean_mse_ratio_bs8_over_bs16`

## Secondary claim: theory_decomposition_alignment

Analytical MSE predictions against the evaluator's simulation of the same settings.
- **Metric**: `theory_settings_outside_tolerance` (primary; relative error above 0.20)
- Reported only: `mean_theory_to_simulation_relative_error`, `max_theory_to_simulation_relative_error`, `mean_xmax_share_abs_error`, `mean_zero_scale_share_abs_error`
