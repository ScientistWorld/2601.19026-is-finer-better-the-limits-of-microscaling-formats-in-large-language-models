# Overview

- **Paper ID:** 2601.19026
- **Title:** Is Finer Better? The Limits of Microscaling Formats in Large Language Models
- **Domain:** LLM quantization / numerical formats
- **TL;DR:** The paper shows that smaller FP4 microscaling blocks can be worse when scale quantization lacks dynamic range, and proposes FP8 UE5M3 scales as a hardware-friendly mitigation.

## Short Summary

The paper studies FP4 microscaling, where each small block of tensor elements shares a scale. It finds that quantizing those scales to FP8 UE4M3 can make narrow distributions behave anomalously: block size 8 may have higher error than block size 16. The authors explain the effect with a theoretical MSE decomposition and propose unsigned FP8 E5M3 scales, which preserve mantissa width while expanding dynamic range.

## Key Results

- FP4 with UE4M3 scales shows an MSE crossover around sigma `2e-2` for block sizes 8 and 16.
- About 25% of parent blocks in a representative LLM tensor show higher MSE at block size 8 than 16 under UE4M3 scales.
- UE5M3 lowers the minimum nonzero scale from `2^-9` to `2^-17` while keeping 8 scale bits and 3 mantissa bits.

---

# Problem Definition

## Research Question

How can very-low-precision block quantization preserve accuracy when tensor blocks contain small-magnitude values? The benchmark asks whether a quantization system can keep reconstruction error low as block granularity changes, especially for narrow tensor distributions that are common in language-model weights and activations.

## Why It Matters

Sub-8-bit inference and training formats reduce memory traffic and arithmetic cost, but small numerical design choices can create large accuracy regressions. A useful solution should make fine-grained quantization reliable without adding expensive global correction steps.

## Success Criteria

A successful system should show low mean squared reconstruction error on controlled tensor distributions, avoid cases where smaller blocks unexpectedly become worse than larger blocks, and keep the scale representation compact enough for hardware-style deployment.

---

# Paper's Method

## Key Contribution

The paper analyzes a counterintuitive failure mode in FP4 microscaling quantization: decreasing block size can increase error when the shared block scales are themselves quantized to a narrow-range FP8 format. It then proposes an unsigned FP8 E5M3 scale format that keeps 8 scale bits and 3 mantissa bits while greatly extending the scale dynamic range.

## Approach

The method partitions tensors into fixed-size blocks. Each block uses its absolute maximum divided by the FP4 E2M1 maximum value, 6, as the block scale. The scale is either left effectively unquantized, quantized to unsigned FP8 E4M3, quantized to unsigned FP8 E4M3 after dynamic per-tensor scaling, or quantized to the proposed unsigned FP8 E5M3 format. Elements are divided by the block scale, rounded to the nearest FP4 E2M1 level, and multiplied by the scale to reconstruct the tensor.

The paper studies this computation experimentally on LLM weights/activations and on ideal Normal distributions. It also derives a theory that decomposes FP8-scale error into non-maximum element error, maximum-element scale error, and zero-scale rounding; this workspace includes a lightweight version of that decomposition for the Normal-distribution benchmark.

## Main Claims

The primary claim is that narrow tensor distributions can suffer a block-size inversion under FP4 microscaling with FP8 UE4M3 scales, so finer blocks are not always better. The proposed UE5M3 scale format mitigates this failure by expanding scale dynamic range without requiring dynamic global per-tensor scaling. Secondary claims include close agreement between the theoretical MSE framework and synthetic Normal-distribution simulations, and low hardware overhead for UE5M3 support.

---

# Evaluation

## Metrics

The main metric is dequantized tensor mean squared error (MSE), computed between the original floating-point tensor and the reconstructed tensor after block quantization. Lower is better.

The benchmark also reports whether the block-size trend is inverted at a narrow distribution setting: `inversion_present` is 1 when block size 8 has higher MSE than block size 16, and 0 otherwise. Constraint metrics record scale storage and format properties: total scale bits, mantissa bits, minimum nonzero scale, and whether the method requires a global per-tensor scaling step.

## Baselines and Targets

Reference baselines include an unconstrained high-precision shared-scale condition and a compact 8-bit shared-scale condition. Published reference results report that a compact shared-scale format can show a block-size 8 versus 16 crossover around sigma `2e-2`, while high-precision shared scales stay monotonic. They also report that roughly 25% of parent blocks in a representative language-model tensor have higher MSE at block size 8 than 16 under the compact shared-scale condition.

## Evaluation Protocol

A candidate method must produce an artifact at `outputs/microscaling_results.json` or pass an artifact path to `scripts/evaluate.sh`. The artifact contains MSE measurements on controlled tensors over a fixed sigma sweep and block sizes 8, 16, and 32, plus metadata for any scale-format constraints being claimed. The evaluator is independent of the candidate implementation and writes `scoring/scores.json`.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 1 total (1 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-26 22:11] - none
- Read the paper and identified FP4 microscaling with FP8 scale quantization as the core algorithm.
- Implemented the quantization pipeline and prepared a CPU reproduction job, but no job result has been returned yet.

### [2026-05-26 22:28] - core_claim
- CPU job `8cb683bd-73b` ran the FP4 microscaling reproduction end-to-end and wrote `outputs/microscaling_results.json` plus `scoring/scores.json`.
- UE4M3 scales reproduced the paper's central failure mode: at `sigma=0.01`, block size 8 had `1.627x` the MSE of block size 16, while BF16/non-quantized scales stayed monotonic.
- UE5M3 reproduced the proposed mitigation: at `sigma=0.02`, it reduced UE4M3 block-size-8 MSE by `86.70%` without requiring global per-tensor scaling.
- `python validate.py --compare` passed all scoring and structure checks.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `secondary_claims` | **Status**: error
- **Working time**: 8m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 15m | **GPU**: 0.0h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `secondary_claims` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: secondary_claims**
