# Train/Test Evaluation Design Notes

## Checks Performed

- Read `eval/train/evaluate.py`, `eval/test/evaluate.py`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `scoring/reference.json` side by side.
- Confirmed `evaluate_test.sh` calls `eval/test/evaluate.py` and writes `scoring/scores_test.json`; `evaluate_train.sh` calls `eval/train/evaluate.py` and writes `scoring/scores_train.json`.
- Confirmed neither split imports from `method/` or from the opposite split. The evaluators read `outputs/microscaling_results.json` artifacts rather than rerunning the method.
- Confirmed there are no `scoring/scores_train.json` or `scoring/scores_test.json` stubs.
- Ran `bash -n` on both train/test wrapper scripts only; no experiments or evaluators were run.

## Changes Made

- Added BF16-relative MSE metrics to both `normal_mse_crossover` and `ideal_distribution_robustness`.
  - This closes a gaming path where a candidate could improve inversion-style ratios while degrading absolute reconstruction quality.
  - Train and test compute the same metric definitions on their existing complementary sigma and distribution slices.
- Tightened `scale_range_mitigation` for unknown future formats.
  - Known shipped formats still get explicit fallback metadata for `ue4m3`, `ue4m3_s`, and `ue5m3`.
  - Unknown candidate scale formats must now provide `metadata.scale_formats` with scale width and mantissa information instead of silently receiving the 8-bit/3-mantissa/no-global-scale assumption.
- Added required `description` fields for every metric in `scoring/reference.json`.
- Set fixed coverage counters (`distributions_tested`, `settings_tested`) to coefficient `0.0` so they remain coverage checks instead of constant ranking signal.
- After the first real split run, set `fraction_parent_blocks_inverted` to coefficient `0.0`.
  - The metric is still emitted in both score files as a useful diagnostic.
  - It is computed from a single global artifact field at sigma `0.01`, so it is not an independently held-out train/test metric and should not affect rankings.
- After validation attempt 1, changed binary/static primary metrics to split-sensitive scientific quantities.
  - `normal_mse_crossover` now ranks by continuous `mse_ratio_bs8_over_bs16`; `inversion_present` remains a reported diagnostic.
  - `ideal_distribution_robustness` now ranks by continuous `mean_mse_ratio_bs8_over_bs16`; `inversion_rate` remains a reported diagnostic.
  - `scale_range_mitigation` now ranks by `scale_floor_over_primary_sigma`, which normalizes the method's minimum positive scale by the train/test slice's primary distribution scale.
  - The held-out Normal primary sigma is now `0.01`, so UE4M3's test inversion flag remains consistent with the paper while the primary metric still differs from train.

## First Runtime Results

- Job `1e53b875-c6a` completed with exit code `0` on a CPU test resource.
- The job wrote both `scoring/scores_train.json` and `scoring/scores_test.json`.
- Every experiment in `scoring/reference.json` is present in both split score files, and each experiment has matching method identifiers across train and test.
- Train/test scores are not byte-identical: the Normal, robustness, theory, and normalized scale-range primary metrics show movement across their complementary sigma/distribution settings.
- `python validate.py` passes after the primary-metric fixes.

## Runtime Concerns For Next Iteration

- The BF16-relative metrics appeared in both split score files.
- The quality metrics require candidate artifacts to retain the `bf16_scales` reference entries in `normal_sweep` and `ideal_distribution_robustness`. That is intentional for this artifact schema, but a future method that omits the reference baseline will fail evaluation until it emits the same comparison anchors.
- A future artifact schema could record per-block inversion at train/test-specific sigmas, at which point `fraction_parent_blocks_inverted` could be promoted back from diagnostic context to a ranking metric.
- Git worktree-wide status/diff commands hit an unrelated pre-existing `manifest.json` file-type issue. I used path-scoped git commands for the files touched in this pass.
