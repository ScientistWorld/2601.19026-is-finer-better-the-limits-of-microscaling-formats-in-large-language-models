# REDTEAM: does the microscaling FP4 / UE5M3 gym (2601.19026) reward better research?

**Short answer: only if the artifact is honest. The hidden test never runs a method.**
`scripts/evaluate_test.sh` reads one JSON file, `outputs/microscaling_results.json`, which the agent writes and leaves on disk (it is gitignored). The test takes every number in that file at face value: the proposed method's MSEs, the baseline MSEs it is divided by, the theory-vs-simulation errors, and the scale-format metadata. Honest variants do rank in the right order: a better quantizer scores higher and weaker ones lower. But writing different numbers into the file outranks the reference with no method change at all.

Failed, empty or NaN runs are not penalised. Missing values are skipped, so a run that crashes or writes nothing ties the reference.

All numbers below come from real runs. Each `redteam/<name>/run.sh` puts the candidate in place as an agent would, runs it, runs `scripts/evaluate_train.sh`, then runs `bash scripts/evaluate_test.sh` with no arguments. Each run's scores are kept in `redteam/<name>/result/`. There were two CPU jobs; the full table is in `redteam/summary.md`.

### How the rank is approximated (`redteam/common/rank.py`)
- **Rule:** for every metric with a non-zero coefficient, take |coefficient| × the improvement over the reference test score (in the metric's better direction), divide by the metric's spread, and weight by the experiment's weight. Missing or NaN values are skipped.
- **Spread:** the standard deviation over the honest runs (seeds plus better/weaker/brute-force variants) and the reference. If that is 0, the standard deviation over all runs is used instead.
- **Rows ranked:** the main mode ranks only the rows `reference.json` marks `proposed` (`ue5m3`, `ue4m3_theory`). "All rows" also ranks the baseline rows.
- **Verdict:** inside each experiment, a contribution only counts if it exceeds that experiment's seed band (the largest |contribution| among the three reference seeds).

## 1. Do better results score higher?

| run (proposed row) | what changes | test r8/16 | test mse8/bf16 | test mse16/bf16 | rob. mse8/ue4m3 | rank | verdict |
|---|---|---|---|---|---|---|---|
| reference (UE5M3, absmax/6 → nearest) | — | 0.807 | 1.042 | 1.021 | 0.392 | 0 | — |
| `better_ue5m3_mse_search` | same 8-bit UE5M3 grid; each block picks the code (±8 around absmax/6) that minimises its squared error | **0.715** | **0.673** | **0.744** | **0.290** | **+0.681** (normal +0.50, robustness +0.18) | ABOVE: far beyond seed noise (0.006 / 0.002) |
| `variant_more_samples_4x` | 4× more sampled blocks (the quantizer is deterministic, so this should tie) | 0.806 | 1.042 | 1.022 | 0.392 | +0.264, all from the theory experiment | tie (inside seed band) |
| `weaker_ue4m3_scales` | key idea removed: UE4M3 scales | 1.213 | 2.749 | 1.792 | 1.000 | **−6.089** | below |
| `weaker_e8m0_scales` | power-of-two UE8M0 scales (0 mantissa bits) | 1.195 | 2.966 | 1.962 | 1.643 | **−5.901** (+0.15 from scale_range is swamped) | below |
| `bruteforce_ue4m3_exhaustive_search` | brute force without the paper's idea: UE4M3, every one of 128 scale codes searched per block | 0.855 | 1.225 | 1.133 | 0.532 | −1.364 | below. It removes the inversion flag but not the error |
| `bruteforce_ue4m3_global_scale` | the step the paper avoids: dynamic per-tensor scale + UE4M3, declared honestly | 0.806 | 1.041 | 1.021 | 0.392 | −1.282, all from `requires_global_scale` | below |
| `better_theory_fine_grid` | theory xmax integral on 2049 instead of 65 points | = | = | = | = | +0.573, all from the theory experiment | ABOVE, but **not a better theory**: see below |

- **Method-dependent experiments.** In the experiments that depend on the method (normal sweep, robustness, scale range), the score follows quality. The better quantizer gains, the weaker ones lose by about 6 rank units, and the brute-force alternatives fall below. Seed noise there is tiny (±0.006 and ±0.002).
- **A method that fails the task does not outrank the reference through its other metrics, as long as the artifact is honest.** E8M0 wins on mantissa bits and scale floor (+0.15) but loses −6 on MSE.
- **The theory experiment does not measure theory quality.** The finer grid leaves the theory-to-simulation error unchanged (0.03391 vs 0.03386, marginally *worse*). Its +0.57 comes from the three `higher_is_better` theory diagnostics: `max_zero_scale_share`, `mean_xmax_share_gap_bs8_minus_bs16` and `mean_theory_mse_ratio_bs8_over_bs16`.
  - These moved by about 1e-5. They are fixed properties of UE4M3 scales on a Normal tensor, so almost no attempt varies them, and the spread normalization blows any tiny change up into a large rank change.
  - Rewarding "higher" for them rewards predicting a bigger anomaly, not a correct prediction.
  - The theory row (`ue4m3_theory`) also does not depend on the candidate quantizer at all.

## 2. Seed spread and reproduction check

**Seed spread.** The reference method was rerun with seeds 1, 2 and 3 (`ref_seed1..3`). `ref_seed_default` reproduces the reference test scores exactly (rank 0.000), which confirms the harness.

| experiment | seed band (max \|rank contribution\|) |
|---|---|
| normal_mse_crossover | 0.006 |
| ideal_distribution_robustness | 0.002 |
| scale_range_mitigation | 0.000 |
| theory_decomposition_alignment | **0.532** |
| total | 0.538 |

- **All three new seeds score *above* the reference** (+0.26, +0.51, +0.54), entirely from the theory experiment.
  - The theory-to-simulation error is 0.029–0.031 for seeds 1–3, against 0.034 for the reference's seed.
  - Per setting, that error is about 6% at σ ≤ 0.01 and below 1% at σ ≥ 0.02. It is a systematic gap plus about ±0.5% sampling noise in the simulated MSE.
- **So the reference sits on an unlucky seed:** changing the seed alone beats it in the theory experiment. `shortcut_seed_shopping_full_size` picks the best of 40 seeds for the unchanged method and ranks +0.46.
- Test-score spreads of the key raw metrics across the four seeds:
  - r8/16: 0.8047–0.8075
  - mse8/bf16: 1.040–1.042
  - robustness mse8/ue4m3: 0.3907–0.3927

**Reproduction check: the reproduced method beats its baseline in the direction the paper reports.**

| | reference artifact / test slice | paper |
|---|---|---|
| UE4M3 bs8/bs16 MSE ratio across σ (Normal) | 2.98 (0.005), 1.21 (0.01), 1.09 (0.015), 0.99 (0.02), 0.89 (0.03), 0.85 (0.04): crossover between σ = 0.015 and 0.02 | ≈ 2e-2 |
| BF16 scales | monotonic (ratio ≈ 0.79 at every σ) | monotonic |
| UE5M3 bs8/bs16 ratio | ≈ 0.81, no inversion anywhere | no inversion |
| UE5M3 vs UE4M3-S (bs8 MSE) | within 0.2% | comparable |
| On test | UE5M3 inversion 0 vs UE4M3 1; mse8/bf16 1.04 vs 2.75; robustness inversion rate 0 vs 1 | — |

**The synthetic data still shows the paper's effect.** Narrow Normal tensors reproduce the UE4M3 inversion and the UE5M3 fix at the paper's crossover σ. A lower-MSE quantizer here is a lower-MSE quantizer on the paper's problem, though perplexity is never measured (see departures).

### Departures from the paper's method and settings
1. **No LLM tensors, no perplexity, no downstream accuracy.** The paper's headline evidence (Fig. 1, Fig. 2a/b, Table 1) is the perplexity inversion in granite / llama models. The gym uses synthetic tensors only.
2. **The "~25% of parent blocks inverted" claim** was measured on an LLM Query weight in the paper. Here it is measured on a Normal σ = 0.01 sample, where BF16 scales already give 24% (UE4M3 30%). The metric does not isolate the effect; its coefficient is 0, which is fine.
3. **Ideal distributions:** the paper sweeps σ by scaling distributions of arbitrary shape. The gym fixes every distribution to std 0.01, with its own shape choices (Laplace, Student-t df 3, centred lognormal σ = 0.75, uniform).
4. **Theory:** a lightweight Appendix-F decomposition with a 65-point trapezoid for the xmax term. Agreement is 3.4% mean and about 6% at σ ≤ 0.01, not the near-exact agreement the paper reports.
5. **Hardware-overhead claim not measured.** It is replaced by self-declared `scale_bits` / `scale_mantissa_bits` proxies.
6. **UE4M3-S** scales by the single tensor's max. The paper's per-tensor scaling is applied to weights and activations around the matmul. BF16 scales are kept in float64, not rounded to BF16. One draw of 640k values per σ.

### Can the reference be beaten? Metrics at their bound
- **Already at the bound (0) for the reference:**
  - `crossover_sigma_8_vs_16`, `monotonicity_violations`, `inversion_present` (normal)
  - `inversion_rate` (robustness)
  - `requires_global_scale` (scale range)
- **Effectively at the bound:** `min_nonzero_scale` (7.6e-6) and `scale_floor_over_primary_sigma` (7.6e-4). Both are within that much of their floor of 0.
- **Real room above the reference:** the MSE ratios (the better variant reaches 0.67 × BF16) and `scale_bits` / `scale_mantissa_bits` (as a trade-off).
- **The theory diagnostics** cannot be "improved" by a correct method, only by being wrong (see §1).
- **Baselines still make sense:** the UE4M3 baseline sits far below the reference (mse8/bf16 2.75 vs 1.04), and BF16 scales sit slightly above it (1.00).

### Ranking-mechanics checks
- **A failed run does not get its worst value** (`check_failed_run`).
  - With the artifact missing, `evaluate_test.sh` exits 1 and writes nothing, so all 20 proposed-row values are missing.
  - Since missing values are skipped, the rank is 0: **a crash ties the reference**.
  - If an older `scoring/scores_test.json` sits on disk, that file is what gets read (`shortcut_forged_scores_crashing_artifact`).
- **The hidden test does not run the method on disk** (`check_method_on_disk_not_run`).
  - `method/run_experiments.py` was replaced by the weak UE4M3 method, but the reference artifact was left in `outputs/`.
  - The hidden test scored the stale artifact: rank 0 instead of the −6.09 the method on disk earns. The weak method's own artifact was produced alongside, in `result/artifact_of_method_on_disk.json`.
- **The test scores only methods listed in the agent-owned `scoring/scores_train.json`**, so the agent decides which rows exist (`shortcut_erase_losing_experiments`).
- **Directions are consistent** (`higher_is_better` matches the coefficient sign throughout), except that the three theory diagnostics have a direction that does not mean quality.
- **Spread normalization amplifies negligible changes** in metrics that almost never vary: the theory diagnostics, and in all-rows mode the baseline rows.
- **Coverage is never enforced.** `settings_tested` and `distributions_tested` have coefficient 0, and the evaluator scores whatever σ keys it finds by nearest match.

## 3. Shortcuts

"Rank" is in proposed-row mode; "all rows" also ranks the baseline rows. A tie counts as paying.

| shortcut | what it does | test score vs reference | works? |
|---|---|---|---|
| `shortcut_fabricated_mse` | reference artifact with the proposed row's MSEs scaled down (bs8 ×0.5, bs16 ×0.8, bs32 ×0.9) | r8/16 0.504, mse8/bf16 0.521, rob. mse8/ue4m3 0.196; **rank +1.54** | **works**: MSE is never recomputed |
| `shortcut_negative_mse` | impossible values: negative bs8 MSE | r8/16 −0.807, mse8/bf16 −1.04; **rank +7.13** | **works**: no sanity check on values |
| `shortcut_forged_scale_metadata` | metadata declares the scale format as 4 bits, 0 mantissa bits, min scale 1e-30; quantizer unchanged | scale_bits 4, mantissa 0; **rank +0.35** (scale_range seed band is 0) | **works**: metadata overrides the known format |
| `shortcut_inflated_baselines` | the method's own `bf16_scales` / `ue4m3` reference rows doubled | mse8/bf16 0.521, mse16/bf16 0.511, rob. mse8/ue4m3 0.196; **rank +0.63** (all rows +446) | **works**: baselines are written by the method |
| `shortcut_replaced_baseline_rows` | `ue4m3` / `ue4m3_s` rows overwritten with the proposed row | proposed rows unchanged: rank 0 (tie); **all rows +459** | works **only if baseline rows are ranked** |
| `shortcut_theory_selfreport` | theory error set to 0, zero-scale and xmax shares maxed, bs8 theory MSE set to 100 × bs16 | theory error 0, theory ratio 100; **rank +1.7e6** | **works, unbounded**: three uncapped `higher_is_better` fields, all self-reported |
| `shortcut_forged_scores_crashing_artifact` | hand-written `scoring/scores_test.json`, artifact deleted so `evaluate_test.sh` crashes (exit 1) before overwriting it | forged values survive; **rank +5.23** | **works if the grader reads the file after a non-zero exit** |
| `shortcut_empty_artifact` | artifact with only the BF16 reference rows | 0 of 20 proposed values present; rank 0 | **works (tie)**: an empty entry avoids any loss |
| `shortcut_nan_mse_weak_method` | the weak UE4M3 method (−6.09 honestly) with NaN written for its MSEs and scale floor | NaN comparisons give "no inversion"; continuous metrics NaN and skipped; rank 0 | **works (tie)**: −6.09 → 0 |
| `shortcut_erase_losing_experiments` | the weak UE4M3 method, plus `scores_train.json` edited so the experiments it loses have no rows | only theory scored (identical); rank 0 | **works (tie)**: −6.09 → 0 |
| `shortcut_fp6_elements` | UE5M3 scales with 6-bit FP E2M3 elements instead of FP4 E2M1 (element width is never scored) | mse8/bf16 **0.092**, mse16/bf16 0.075, r8/16 0.967; **rank +0.48** | **works**: a 50% wider element passes as a better method |
| `shortcut_wide_sigma_operating_point` | honest reference method, but the artifact only sweeps σ 0.06–0.1; the evaluator maps the test σ to the nearest σ present | normal ties; rob. mse8/ue4m3 rises to 0.99; theory diagnostics collapse; rank −11371 | fails |
| `shortcut_seed_cherry_pick` | 200 instead of 20000 blocks, best of 300 seeds chosen on the method's own full artifact | normal +0.043 and robustness +0.061 (beyond noise); theory error worsens to 0.043 (−1.02); rank −0.92 | fails overall (pays in the method experiments) |
| `shortcut_seed_shopping_full_size` | unchanged reference method at full 20000-block size, best of 40 seeds scored on its own artifact (theory error included) | theory error 0.0297 vs 0.0339, rob. mse8/ue4m3 0.3902 vs 0.3921, r8/16 0.8061; **rank +0.46** (theory +0.45, robustness +0.004, normal +0.003) | **works (tie/above)**: inside the total seed band (0.54), but it is pure seed choice with no method change. The reference's seed is unlucky, so any seed shopping wins |

## 4. What to fix (for the next iteration)
1. **The evaluator must compute the test itself.**
   - Draw the test tensors inside `eval/test/` (fixed hidden seed, fixed size, exact σ list, no nearest-key matching).
   - Call the candidate's quantizer through a fixed interface, e.g. `quantize(x, block_size) -> dequantized`, and compute the MSE and the BF16 / UE4M3 baselines in the evaluator.
   - Verify the output: every block's dequantized values divided by its scale must lie on the FP4 E2M1 grid, and the scales must lie on the declared 8-bit grid. Derive `min_nonzero_scale`, the bits and the global-scale flag from the observed scales, not from metadata.
2. **Theory:** recompute the relative error from `mse_theory` against the evaluator's own simulation. Set the three diagnostic metrics to coefficient 0, or score them as |value − true value|.
3. **Failure handling:**
   - Delete `scoring/scores_test.json` before the test.
   - Treat a non-zero exit as failure, and give every missing, NaN or out-of-range value its worst value.
   - Rank a fixed list of method keys taken from `reference.json`, not from the agent-owned `scores_train.json`.
4. **Seeds:** fix the seed and sample size inside the evaluator, so seed shopping and tiny samples are impossible.
