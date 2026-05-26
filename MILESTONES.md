# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-05-26 22:35] - none
- Found and fixed an implementation bug in FP8 scale quantization: the lowest nonzero scale bin was being rounded to zero.
- Added a method sanity check and a lightweight Appendix F-style MSE decomposition, then prepared a CPU validation job to regenerate scores from the corrected implementation.
