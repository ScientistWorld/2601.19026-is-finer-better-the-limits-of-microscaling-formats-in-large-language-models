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

How can very-low-precision block quantization keep reconstruction error low when tensor
blocks contain small-magnitude values? In block ("microscaling") formats, each small block
of 4-bit elements shares one compactly stored scale. The benchmark asks how to choose the
scale representation and the rule that picks each block's scale so that error stays low,
and finer blocks are never worse than coarser ones, across tensors whose spread ranges from
extremely narrow (weights of some language-model layers) to wide and outlier-heavy
(activations).

## Why It Matters

Sub-8-bit inference and training formats reduce memory traffic and arithmetic cost, but
small numerical design choices can create large accuracy regressions. A useful solution
should make fine-grained quantization reliable without adding expensive global correction
steps (such as a dynamic per-tensor rescaling) and without making the scale wider or more
expensive to multiply.

## Success Criteria

- Low MSE relative to a high-precision-scale reference, on narrow Normal tensors, on
  non-Normal tensors of held-out shapes, and across a very wide range of tensor spreads.
- No block-size inversion (block size 8 worse than 16) and no blocks whose scale underflows to zero.
- Scale kept within 8-bit storage and at most 3 mantissa bits, derived per block from the
  block's maximum, with no global scaling.
- An analytical error model that predicts the measured MSE of this kind of quantizer within
  tolerance.

---

# Paper's Method

## Key Contribution

The paper analyzes a counterintuitive failure mode in FP4 microscaling quantization: decreasing block size can increase error when the shared block scales are themselves quantized to a narrow-range FP8 format. It then proposes an unsigned FP8 E5M3 scale format that keeps 8 scale bits and 3 mantissa bits while greatly extending the scale dynamic range.

## Approach

The method partitions tensors into fixed-size blocks. Each block uses its absolute maximum divided by the FP4 E2M1 maximum value, 6, as the block scale, rounded to the nearest value of the scale format: unquantized (BF16), unsigned FP8 E4M3, unsigned FP8 E4M3 after dynamic per-tensor scaling, or the proposed unsigned FP8 E5M3 (smallest scale 2^-17 instead of 2^-9). Elements are divided by the block scale, rounded to the nearest FP4 E2M1 level, and multiplied by the scale to reconstruct the tensor.

In this workspace the proposed quantizer is served to the evaluators as a declarative spec (`method/cli.py quantizer-spec --method ue5m3`): the 255 UE5M3 scale values plus round-to-nearest breakpoints at 6 x the midpoints between adjacent scales.

The paper also derives a theory (App. F) that decomposes the FP8-scale error into non-maximum element error, maximum-element scale error, and zero-scale rounding for Normal tensors; `method/cli.py theory --method ue4m3_theory` implements it for any set of scale levels.

## Main Claims

The primary claim is that narrow tensor distributions can suffer a block-size inversion under FP4 microscaling with FP8 UE4M3 scales, so finer blocks are not always better. The proposed UE5M3 scale format mitigates this failure by expanding scale dynamic range without requiring dynamic global per-tensor scaling. Secondary claims include close agreement between the theoretical MSE framework and synthetic Normal-distribution simulations, and low hardware overhead for UE5M3 support.

## Where it falls short (measured by the gym)

- Round-to-nearest of absmax / 6 is not the MSE-optimal way to pick a block scale on a 3-mantissa-bit grid: UE5M3 sits about 1-4% above the BF16-scale MSE on narrow Normal tensors.
- UE5M3's own floor: below sigma ~1.5e-4 block scales fall into its subnormal range (fewer effective mantissa bits) and eventually underflow to zero, so the MSE rises 1.1-4x above BF16 scales, the same mechanism the paper identifies for UE4M3 at sigma ~1e-2.
- The analytical framework truncates non-maximum elements at 6·s instead of at the block maximum; its error reaches ~11% near UE4M3's subnormal range.

---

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 42m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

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

### [2026-11-24 08:30] - secondary_claims
- Hardening: the hidden test now runs the method through `scripts/method_cli.sh` (declarative quantizer spec + theory predictions), draws every tensor itself, computes baselines and all metrics, enforces the 8-bit / 3-mantissa-bit / absmax-only / no-global-scale constraints, and gives failed runs worst values.
- Verified with `redteam/hardening/` (jobs `807fa7f6-fda`, `2e9f1283-a4e`): better variants rank above the reference on test and train, weaker below, all REDTEAM shortcuts closed or tied; see HARDENING.md.

</details>


---

# Reproduction Milestones

**Current: secondary_claims**
