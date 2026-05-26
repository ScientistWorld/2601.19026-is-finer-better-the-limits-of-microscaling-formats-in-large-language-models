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

## Runtime Concerns For Next Iteration

- I did not execute the Python evaluators, per the file-edit-only instruction. The runner should check that the new BF16-relative metrics appear in both split score files.
- The new quality metrics require candidate artifacts to retain the `bf16_scales` reference entries in `normal_sweep` and `ideal_distribution_robustness`. That is intentional for this artifact schema, but a future method that omits the reference baseline will fail evaluation until it emits the same comparison anchors.
- `fraction_parent_blocks_inverted` still comes from a single artifact field, so it is not independently split between train and test. The added BF16-relative metrics reduce reliance on that shared field, but a future runner could improve the artifact schema by recording per-block inversion at train/test-specific sigmas.
- Git worktree-wide status/diff commands hit an unrelated pre-existing `manifest.json` file-type issue. I used path-scoped git commands for the files touched in this pass.
