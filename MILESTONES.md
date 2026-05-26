# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-26 22:24] - method_runs
- Implemented the paper's block-wise FP4 E2M1 microscaling quantization with non-quantized, UE4M3, per-tensor-scaled UE4M3, and proposed UE5M3 scale formats.
- Ran the reproduction pipeline end to end and produced `outputs/microscaling_results.json` plus `scoring/scores.json`.

### [2026-05-26 22:31] - core_claim
- Reproduced the paper's central synthetic-tensor mechanism: UE4M3 scale quantization can make FP4 block size 8 worse than block size 16 on narrow Normal distributions.
- Verified the proposed UE5M3 scale format removes that block-size inversion while keeping 8 scale bits, 3 mantissa bits, and no global per-tensor scaling.
- `python validate.py --compare` passes with method/evaluation separation intact.

### [2026-05-26 22:36] - core_claim_plus
- Added and ran an ideal-distribution robustness experiment covering Normal, Laplace, Uniform, Student-t, and centered Lognormal samples.
- Job `75fdbc5a-74b` completed successfully and `python validate.py --compare` passed.
- UE4M3 showed block-size inversion on 4 of 5 added distributions, while UE5M3 showed 0 inversions and retained the same 8-bit, 3-mantissa-bit scale constraint without global scaling.
