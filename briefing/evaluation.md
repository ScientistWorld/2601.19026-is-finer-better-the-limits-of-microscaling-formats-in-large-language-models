# Evaluation

## What is measured

The main quantity is the dequantized-tensor mean squared error (MSE) between an original
floating-point tensor and its reconstruction after block quantization, reported relative
to a high-precision-scale reference on the same tensor (1.0 = as good as 16-bit block
scales, lower is better). The evaluators also count:

- **block-size inversions**: settings where block size 8 has higher MSE than block size 16
  (finer blocks should never be worse);
- **zero-scale blocks**: blocks with nonzero content whose scale decodes to 0, so that every
  element is lost.

All tensors are drawn by the evaluators themselves from fixed seeds and never leave the
evaluator process. The method does not produce numbers that are scored; it hands over a
quantizer description and analytical predictions, and the evaluators compute everything.

## The interface: `scripts/method_cli.sh`

The evaluators run the method on disk only through this script, from `/home/user`:

```
bash scripts/method_cli.sh quantizer-spec --method ue5m3 --out SPEC.json
bash scripts/method_cli.sh theory --method ue4m3_theory --settings IN.json --out OUT.json
```

**Quantizer spec** (`quantizer-spec`). A JSON object:

```json
{
  "scale_table": [0.0, 7.6e-06, ...],
  "scale_rule": {
    "8":  {"breakpoints": [b1, b2, ...], "codes": [c0, c1, c2, ...]},
    "16": {...},
    "32": {...}
  }
}
```

- `scale_table[k]` is the decoded value of scale code `k` (at most 256 entries: 8-bit scale storage).
- For a block of the given size with absolute maximum `a`, the scale code is
  `codes[i]` with `i = number of breakpoints strictly below a` (a block exactly on a
  breakpoint takes the lower interval). `breakpoints` must be non-negative and strictly
  increasing, `len(codes) == len(breakpoints) + 1` (at most 65536 breakpoints), codes are
  integers indexing `scale_table`. Rules are required for block sizes 8, 16 and 32.
- The evaluator then sets the block scale `s = scale_table[code]`, rounds every `x / s` to
  the nearest FP4 E2M1 level (±{0, 0.5, 1, 1.5, 2, 3, 4, 6}, saturating at ±6; `s = 0`
  zeroes the block) and reconstructs `s · level`.

**Theory predictions** (`theory`). The settings file lists
`{"id", "sigma", "block_size", "scale_format", "scale_exponent_bits", "scale_mantissa_bits",
"scale_levels", "element_format"}`: zero-mean Normal tensors of standard deviation `sigma`,
FP4 E2M1 elements, block scales rounded to the nearest of `scale_levels` (or to zero below
half the smallest level). The output is
`{"predictions": [{"id", "mse_total", "mse_not_xmax", "mse_xmax", "mse_zero_scale"}]}`:
the expected per-element MSE and its split into error on non-maximum elements, error on
each block's maximum element, and error from blocks whose scale is zero. The evaluator
simulates the settings only after the predictions are written.

## Constraints (a violation fails the run)

- Scale storage: at most 256 codes. Every positive scale value must be representable with
  at most 3 mantissa bits (same multiplier cost as an FP8 E4M3 scale), and lie in
  [2^-149, 2^127]. Values must be finite and non-negative.
- Elements are FP4 E2M1 with nearest rounding (applied by the evaluator).
- The scale of a block depends only on that block's absolute maximum and the block size
  (online, hardware-style scale generation). There is no per-tensor or global scale.
- Theory predictions must be finite and non-negative, one per setting.

If the CLI crashes, writes malformed output, or breaks a constraint, the run is marked
failed (`_metadata.run_status`) and every proposed row of every experiment gets that
metric's worst value (the all-zero reconstruction for MSE ratios; 1 for rates and
fractions).

## Baselines (computed by the evaluator on the same tensors)

- `bf16_scales`: block scale absmax / 6 kept in BF16 (16-bit scales, the unconstrained reference);
- `ue4m3`: a compact 8-bit floating-point scale with a narrow range (smallest scale 2^-9);
- `ue4m3_s`: the same compact scale after a dynamic per-tensor rescaling of the whole tensor
  (the global step the constrained setting rules out).

## Running it

- `bash scripts/evaluate.sh` / `bash scripts/evaluate_train.sh`: visible train slice,
  writes `scoring/scores.json` / `scoring/scores_train.json`.
- `bash scripts/evaluate_test.sh`: the hidden test (no arguments), writes
  `scoring/scores_test.json`. It uses a different seed and interleaved settings (other
  sigmas, other distribution families) than the train slice.

Each evaluation takes about a minute on one CPU core.
