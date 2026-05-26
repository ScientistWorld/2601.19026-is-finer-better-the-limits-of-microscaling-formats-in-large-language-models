# Scientist Constraints

## Data

Use the provided synthetic Normal-distribution evaluation protocol and sigma sweep. Do not replace it with easier distributions, hand-picked tensors, or model-specific data unless adding a separate experiment. The benchmark isolates numerical quantization behavior, so changing the distribution changes the problem.

## Format Budget

Scale representations must stay within 8 bits for the main comparison. Methods that use 16-bit scales, full-precision side channels, or additional per-block metadata should be reported separately and must not be compared as the constrained main result.

## Global Scaling

A result claiming to improve the constrained target must not require dynamic global per-tensor scaling. Global scaling is tracked as a separate baseline condition because the benchmark rewards compact local representations without that correction.

## Compliance Checklist

- [ ] Evaluation uses the provided Normal tensor sweep and block sizes.
- [ ] Main scale representation uses no more than 8 bits.
- [ ] Main constrained result does not require dynamic global per-tensor scaling.
- [ ] `scripts/evaluate.sh` writes `scoring/scores.json` without importing from `method/`.
