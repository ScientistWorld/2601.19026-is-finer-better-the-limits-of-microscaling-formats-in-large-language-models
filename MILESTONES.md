# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

### [2026-05-26 22:35] - none
- Found and fixed an implementation bug in FP8 scale quantization: the lowest nonzero scale bin was being rounded to zero.
- Added a method sanity check and a lightweight Appendix F-style MSE decomposition, then prepared a CPU validation job to regenerate scores from the corrected implementation.

### [2026-05-26 22:36] - core_claim
- Audited the workspace from the reset milestone and confirmed the implementation contains the paper's actual FP4 microscaling computation rather than a surrogate model.
- Scores are stale after the quantizer correction, so a CPU validation job is being resubmitted before restoring `core_claim_plus`.

### [2026-05-26 22:39] - secondary_claims
- CPU validation job `375ed498-341` completed successfully and regenerated scores from the corrected scale rounding implementation.
- Restored `core_claim_plus`: UE4M3 shows the paper's finer-block inversion on Normal tensors, while BF16 scales, UE4M3-S, and UE5M3 avoid it.
- Reached `secondary_claims`: the robustness experiment covers five ideal distributions, and the analytical decomposition aligns with simulation within `3.0%` mean relative error across eight Normal settings.

### [2026-05-26 23:01] - secondary_claims
- Audited the scaffold with parallel read-only inspections and confirmed the method/eval separation and FP4 microscaling implementation are sound.
- Filled the missing default `scores.json` metrics declared in `reference.json`.
- Updated `scripts/run.sh` so the next CPU job regenerates the method artifact before evaluating, avoiding reliance on a stale or gitignored `outputs/` file.

### [2026-05-26 23:05] - secondary_claims
- Final verification confirmed the claimed milestone remains justified.
- Tightened from-scratch-facing documentation to avoid leaking solution details.
- Made the default evaluator enumerate candidate method keys from artifacts while preserving the existing reproduced scores.
- Re-ran `scripts/evaluate.sh`, `python validate.py --compare`, and evaluator bytecode checks successfully.

### [2026-05-26 23:09] - secondary_claims
- Launched read-only paper and codebase sub-agents to re-audit the reproduction against the paper's algorithmic requirements.
- Fixed `scripts/method.sh` and `scripts/baseline.sh` so custom `--output` artifacts are evaluated instead of silently falling back to the default artifact.
- Added a cheap custom-output smoke run to `scripts/run.sh`; a fresh CPU validation job is being submitted to verify the updated wrappers inside the container.

### [2026-05-26 23:12] - secondary_claims
- Final verifier confirmed `python validate.py --compare` passes for reference, reproduced, train, and test score files.
- Confirmed the public problem/evaluation files remain method-agnostic, and `eval/` reads method-produced artifacts without importing solution code.
- Cleaned generated Python cache directories and recorded the final verification judgment.

### [2026-11-24 08:30] - secondary_claims
- Hardening: the hidden test now runs the method through `scripts/method_cli.sh` (declarative quantizer spec + theory predictions), draws every tensor itself, computes baselines and all metrics, enforces the 8-bit / 3-mantissa-bit / absmax-only / no-global-scale constraints, and gives failed runs worst values.
- Verified with `redteam/hardening/` (jobs `807fa7f6-fda`, `2e9f1283-a4e`): better variants rank above the reference on test and train, weaker below, all REDTEAM shortcuts closed or tied; see HARDENING.md.
