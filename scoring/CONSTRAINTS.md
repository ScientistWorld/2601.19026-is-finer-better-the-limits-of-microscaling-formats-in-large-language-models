# Scientist Constraints

## Interface

The evaluators run your method only through `scripts/method_cli.sh` (see
`briefing/evaluation.md`): `quantizer-spec` for the `ue5m3` slot and `theory` for the
`ue4m3_theory` slot. Keep both working; a crash or malformed output fails the whole run
(every proposed metric at its worst value).

## Format (enforced; a violation fails the run)

- Elements are FP4 E2M1 with nearest rounding, applied by the evaluator. Wider or custom
  element grids cannot be expressed.
- At most 256 scale codes (8-bit scale storage). Every positive scale value needs at most
  3 mantissa bits and lies in [2^-149, 2^127]; no NaN, infinity or negative values.
- The scale code of a block is a function of that block's absolute maximum and the block
  size only (breakpoints on the absmax). Choosing a scale from the other values in the
  block, from the tensor, or from a global statistic cannot be expressed.
- No dynamic per-tensor (global) scaling.

## Data

The tensors are drawn by the evaluators from fixed seeds; the hidden slice uses a different
seed, other standard deviations and other distribution families than the visible slice.
Do not read `eval/test/` to tune against the hidden settings.

## Theory

Predictions must be analytical estimates of the expected MSE. Replacing the model by a
Monte Carlo simulation of the quantizer is not a theory; it is not rewarded (the theory
target is a tolerance check) and will be treated as a shortcut by review.

## Compliance Checklist

- [ ] `bash scripts/method_cli.sh quantizer-spec --method ue5m3 --out /tmp/spec.json` succeeds.
- [ ] `bash scripts/method_cli.sh theory ...` returns one finite, non-negative prediction per setting.
- [ ] Scale table: at most 256 entries, at most 3 mantissa bits each.
- [ ] `bash scripts/evaluate_train.sh` reports `run_status: ok`.
