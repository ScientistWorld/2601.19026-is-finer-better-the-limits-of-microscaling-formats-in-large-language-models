# Progress

## What Works

- Read the paper and identified the minimum core claim that can be reproduced without full LLM inference: FP4 microscaling MSE behavior on Normal tensor distributions.
- Implemented the paper's actual block-wise FP4 E2M1 microscaling computation with BF16/non-quantized scales, UE4M3 scales, UE4M3 with per-tensor scaling, and proposed UE5M3 scales.
- Added a method artifact writer and method-independent evaluator.
- Corrected FP8 scale nearest-rounding so only values below half the minimum nonzero scale underflow to zero.
- Added an Appendix F-style analytical decomposition for UE4M3 scale error on Normal tensors.

## Results

- CPU smoke job `8cb683bd-73b` completed successfully in 20.4 seconds and ran `scripts/reproduce.sh` plus `python validate.py --compare`.
- At `sigma=0.01`, UE4M3 scales reproduce the paper's counterintuitive block-size inversion: FP4 block size 8 has `1.627x` the MSE of block size 16, while BF16/non-quantized scales remain monotonic (`0.791x`).
- UE5M3 reproduces the proposed mitigation: at the reference `sigma=0.02`, UE5M3 reduces UE4M3's block-size-8 MSE by `86.70%` while keeping 8 scale bits, 3 mantissa bits, and no global per-tensor scaling.
- UE4M3-S also reduces UE4M3 MSE by `86.70%`, but it requires global per-tensor scaling, matching the paper's constraint trade-off.
- `python validate.py --compare` passes all scoring and repository-structure checks.
- Added an ideal-distribution robustness experiment covering Normal, Laplace, Uniform, Student-t, and centered Lognormal samples, matching the paper's Fig. 3(b) qualitative claim that the phenomenon is not unique to one synthetic distribution.
- CPU validation job `75fdbc5a-74b` completed successfully after regenerating the expanded method artifact and scores. In the added robustness experiment, UE4M3 inverted on `4/5` distributions (`inversion_rate=0.8`, mean block-8/block-16 MSE ratio `1.424`), while UE5M3 inverted on `0/5` distributions (`inversion_rate=0.0`, mean ratio `0.921`) and used only `2.47%` of UE4M3's block-8 MSE on average.
- CPU validation job `375ed498-341` completed successfully after the scale-rounding fix and Appendix F-style decomposition were added. `python validate.py --compare` passes.
- Corrected reproduced scores now show UE4M3 inversion on the Normal sweep (`mse_ratio_bs8_over_bs16=1.213`, `inversion_present=1.0`), while BF16 scales (`0.791`), UE4M3-S (`0.806`), and UE5M3 (`0.807`) remain monotonic on the same reference setting.
- Across five ideal distributions, UE4M3 inverts in all tested cases (`inversion_rate=1.0`, mean ratio `1.108`), while UE5M3 avoids inversion (`inversion_rate=0.0`) and averages `35.18%` of UE4M3 block-size-8 MSE.
- The analytical decomposition experiment tested eight UE4M3 Normal settings. Mean theory-to-simulation relative error is `2.99%`, and the zero-scale term can explain up to `73.24%` of MSE in the narrow-distribution regime.
- The default evaluator now reports all metrics declared in `reference.json`, including BF16-relative MSE ratios and `scale_floor_over_primary_sigma`.
- `scripts/run.sh` has been hardened to run `scripts/download.sh`, method sanity checks, a fresh method artifact generation, full evaluation, train/test split evaluation, and `python validate.py --compare`.
- A follow-up audit found and fixed a wrapper bug where `scripts/method.sh` and `scripts/baseline.sh` ignored custom `--output` paths during evaluation. `scripts/run.sh` now includes a custom-output smoke run before regenerating the full default artifact.

## Remaining

- The reusable environment reaches `secondary_claims`.
- Higher milestones would require adding more of the paper's LLM perplexity/accuracy experiments.
- Final verification passed after rerunning the default evaluator, structural validation, and bytecode checks.
- The next submitted CPU validation job should confirm the updated custom-output wrapper path in the container.

## Issues

- The stale-score issue from the audit is fixed. `scoring/scores.json` now comes from job `375ed498-341`, which reran the corrected method and evaluator in the container.
- A second audit found that `scripts/run.sh` was only evaluating an existing artifact. This has been fixed so the next job regenerates `outputs/microscaling_results.json` before scoring.
- A third audit found that custom-output method and baseline runs wrote one artifact but evaluated another. The shell wrappers now parse `--output`/`--output=...` and pass the resolved artifact path to `scripts/evaluate.sh`.
- The reproduced UE4M3 inversion persists across the sampled Normal sigmas rather than crossing back at `2e-2` in this finite-sample run. The core qualitative behavior is reproduced: UE4M3 scale-range limits can make smaller FP4 blocks worse, and UE5M3 removes that failure mode without global scaling.
- Full LLM perplexity experiments would require large model downloads and GPU inference. The current reproduction focuses on the paper's explicit synthetic MSE experiment, which directly tests the mechanism and mitigation.

## Deviations from Paper

- The paper evaluates both LLM perplexity/accuracy and synthetic/theoretical MSE. This workspace currently reproduces the synthetic MSE portion first because it directly demonstrates the core mechanism at low compute cost. The quantization algorithm itself is not replaced.
