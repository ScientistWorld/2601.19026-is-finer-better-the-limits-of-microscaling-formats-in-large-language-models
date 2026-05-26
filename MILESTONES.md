# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-26 22:35] - none
- Found and fixed an implementation bug in FP8 scale quantization: the lowest nonzero scale bin was being rounded to zero.
- Added a method sanity check and a lightweight Appendix F-style MSE decomposition, then prepared a CPU validation job to regenerate scores from the corrected implementation.

### [2026-05-26 22:36] - core_claim
- Audited the workspace from the reset milestone and confirmed the implementation contains the paper's actual FP4 microscaling computation rather than a surrogate model.
- Scores are stale after the quantizer correction, so a CPU validation job is being resubmitted before restoring `core_claim_plus`.
