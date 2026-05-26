# Reproduction Milestones

**Current: core_claim**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-05-26 22:11] - none
- Read the paper and identified FP4 microscaling with FP8 scale quantization as the core algorithm.
- Implemented the quantization pipeline and prepared a CPU reproduction job, but no job result has been returned yet.

### [2026-05-26 22:28] - core_claim
- CPU job `8cb683bd-73b` ran the FP4 microscaling reproduction end-to-end and wrote `outputs/microscaling_results.json` plus `scoring/scores.json`.
- UE4M3 scales reproduced the paper's central failure mode: at `sigma=0.01`, block size 8 had `1.627x` the MSE of block size 16, while BF16/non-quantized scales stayed monotonic.
- UE5M3 reproduced the proposed mitigation: at `sigma=0.02`, it reduced UE4M3 block-size-8 MSE by `86.70%` without requiring global per-tensor scaling.
- `python validate.py --compare` passed all scoring and structure checks.

## Stop Justification
- Core claim reproduced and environment packaged. Remaining work for higher milestones would add LLM perplexity/accuracy experiments or Appendix F decomposition.
