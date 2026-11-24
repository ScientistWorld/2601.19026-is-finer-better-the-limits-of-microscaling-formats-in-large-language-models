# HARDENING: microscaling FP4 / UE5M3 gym (2601.19026)

No `REVIEW.md` existed; this pass fixes what `REDTEAM.md` reported and re-checks the
gym against the hardening requirements. All "after" numbers come from real runs:
`redteam/hardening/run_all.sh` (CPU jobs `807fa7f6-fda` and `2e9f1283-a4e`), results in
`redteam/hardening/results/<run>/`, table in `redteam/hardening/summary.md`. Each run
puts its candidate where an agent would (`method/cli.py`), runs `scripts/evaluate_train.sh`,
then `bash scripts/evaluate_test.sh` with no arguments, exactly as graded.

**Rank used below** (`redteam/hardening/rank.py`): over every scored metric of the proposed
rows, weight × |coefficient| × improvement over the reference (in the metric's better
direction) / spread of that metric across the honest runs. "Before" numbers are
REDTEAM.md's, on the old gym and its own spreads, so only signs and orderings compare.

## 1. What changed

**The hidden test now runs the method and computes everything itself.** Before, it
read `outputs/microscaling_results.json`, an agent-written file, and trusted every MSE,
baseline MSE, theory error and format field in it.

- **Interface.** The evaluators call the method only through `scripts/method_cli.sh`:
  - `quantizer-spec --method ue5m3` returns a *declarative quantizer*: the decoded value of each 8-bit scale code, and per block size a rule mapping the block's absolute maximum to a code (breakpoints).
  - `theory --method ue4m3_theory` returns MSE predictions for settings the evaluator hands over.
- **Hidden test data.** `eval/test/` draws every tensor in memory from a seed only it holds. The tensors never reach the method. The evaluator applies the spec, rounds elements to FP4 E2M1, dequantizes and measures MSE.
- **Theory is scored against the evaluator's own simulation.** It simulates the theory settings only after the predictions are written.
- **Baselines come from eval.** BF16 scales (now actually rounded to BF16, as in the paper), UE4M3 and UE4M3-S are computed by eval on the same tensors.
- **Format constraints are checked from the table, not from metadata. A violation fails the run:**
  - at most 256 codes (8-bit storage);
  - every positive scale needs at most 3 mantissa bits (multiplier cost of UE4M3);
  - values finite, ≥0 and within [2^-149, 2^127];
  - elements fixed to FP4 E2M1;
  - no global scale (a spec cannot express one).
- **The scale may depend only on the block maximum.** This is the paper's own formulation, s = Q_scale(x_max / C).
  - *Why:* if the scale may depend on the whole block, an exhaustive per-block search over the 256 scale codes is a ~20-line brute force. It reaches the per-format optimum, so the test would saturate. (REDTEAM's "better" variant was a ±8-code search: 0.67× BF16 MSE.)
  - *Consequence:* under the absmax-only formulation, the best rule that knows σ reaches ≈0.985× BF16 on Normal tensors (exact integration, `tmp/` calibration), against UE5M3's 1.01–1.04×. So headroom is real but has no brute-force ceiling.
- **Failure handling.**
  - Any CLI crash, malformed output, broken constraint or non-finite prediction marks the run failed (`_metadata.run_status`).
  - Every proposed metric of every experiment then gets its worst value. For MSE ratios that is the all-zero reconstruction, which no valid quantizer can exceed; rates and fractions get 1.
  - `evaluate_test.sh` / `evaluate_train.sh` take no arguments and delete their old score file first.
  - The test scores a fixed row list and ignores `scores_train.json`.
- **Experiments, re-defined as measurements.**
  - `normal_mse_crossover`: MSE / BF16-scale MSE at block sizes 8/16/32 averaged over a σ grid, plus inversion and monotonicity rates.
    - The bs8/bs16 ratio is no longer ranked: it can be lowered by making bs16 worse.
  - `ideal_distribution_robustness`: held-out distribution families on test (Laplace, t3, centered lognormal, 5%×6 Gaussian mixture), against logistic, t5, centered gamma and 10%×3 mixture on train.
  - `scale_range_mitigation`: was self-declared `scale_bits` / `min_nonzero_scale` / `requires_global_scale`. Now measured: fraction of nonzero blocks whose scale underflows to 0, mean log2 and worst MSE/BF16 ratio over Normal and t3 tensors with σ from 2.5e-5 to 63.
  - `theory_decomposition_alignment`: ranked as the fraction of settings where |predicted − simulated| / simulated > 0.20.
    - Raw relative error and component-share errors are reported, not ranked. A Monte Carlo "theory" beats any analytic model on raw accuracy (§3).
    - The three uncapped higher-is-better diagnostics are gone.
    - A `bf16_scales` baseline predictor (ignore scale quantization) shows the claim: it misses tolerance on 58% of test settings.
- **Seeds and sizes are fixed in eval.** Train and test use different seeds. Train grids share the test's narrow endpoints, with an interleaved interior.
- **Weights.** normal 0.4 → 0.35, robustness 0.2, scale range 0.2 → 0.3, theory 0.2 → 0.15.
  - The scale-range experiment now measures the paper's actual mechanism (scale underflow on narrow tensors) and holds most of the headroom.
  - The theory experiment can only be a tolerance check.
- **Packaging.**
  - The authors' repo (`method/upstream_microscaling`, 85 files) is no longer tracked; `scripts/download.sh` clones it at a pinned commit.
  - `eval/evaluate_microscaling.py` and `baseline/run_baseline.py` (artifact readers) were removed; `scripts/evaluate.sh` scores the train slice into `scoring/scores.json`.
  - `briefing/`, `scoring/*.md` and `reference.json` were rewritten to the new gym. The paper's numbers are kept under each experiment's `_paper_reported`.

## 2. Do better results score higher?

| run | what it is | rank before (old gym) | rank after (test) | rank after (train) | paired seeds 11/22/33 |
|---|---|---|---|---|---|
| reference | UE5M3, round-to-nearest of absmax/6 | 0 | 0 | 0 | 0 |
| better_combined | UE5M3 grid shifted 3 octaves down + rounding thresholds tuned per block size | — | **+0.096** | **+0.100** | +0.089 / +0.089 / +0.089 |
| better_range_bias | UE5M3 grid shifted 3 octaves down (keeps its top, fixes its subnormal floor) | — | **+0.079** | **+0.081** | +0.071 / +0.071 / +0.071 |
| better_rounding_thresholds | UE5M3, round to the lower scale until 0.6–0.75 of the gap | — | **+0.007** | **+0.005** | +0.009 / +0.008 / +0.009 |
| better_ue5m3_mse_search (REDTEAM) | per-block ±8-code MSE search | +0.681 | not expressible (scale must come from absmax only, see §1) | | |
| weaker_round_up | UE5M3, always round the scale up | — | −0.342 | −0.331 | |
| weaker_ue4m3_static_shift | UE4M3 grid statically shifted 8 octaves down (narrow-tensor fix that gives up the top) | — | −0.765 | −0.795 | |
| weaker_ue5m1_6bit_scales | 6-bit UE5M1 scales (App. H) | — | −1.607 | −1.630 | |
| weaker_e8m0_scales | power-of-two scales | −5.901 | −4.438 | −4.225 | |
| weaker_ue4m3_scales | key idea removed | −6.089 | −4.925 | −4.463 | −4.872 / −4.868 / −4.874 |
| theory_fine_grid | theory with 2049 instead of 65 quadrature points | +0.573 (spurious) | 0 (tie) | 0 | |
| theory_ignore_zero_scale_term | theory without its zero-scale term | — | −0.522 | −0.391 | |

Raw test values (proposed row):

| run | normal mse8/bf16 | mse16/bf16 | robust mse8/bf16 | zero-scale blocks | range mean log2 | range worst | theory outside tol. |
|---|---|---|---|---|---|---|---|
| reference | 1.0413 | 1.0204 | 1.0856 | 0.00447 | 0.2215 | 10.74 | 0 |
| better_combined | 1.035 | 1.014 | 1.084 | 0 | 0.0664 | 1.17 | 0 |
| better_range_bias | 1.041 | 1.020 | 1.086 | 0 | 0.0726 | 1.17 | 0 |
| better_rounding_thresholds | 1.035 | 1.014 | 1.084 | 0.00447 | 0.2392 | 11.2 | 0 |
| weaker_round_up | 1.237 | 1.137 | 1.425 | 0 | 0.427 | 2.85 | 0 |
| weaker_ue4m3_scales | 2.803 | 1.542 | 9.218 | 0.344 | 2.648 | 224 | 0 |

- **Better results score higher, weaker lower, on both slices.** The paired seed runs give each method the same alternative test tensors; the gains reproduce with paired std 0.0003–0.0006.
- **Unpaired seed band.** The reference re-drawn with seeds 11/22/33 against its default draw spans +0.006 to +0.008, almost all from the extreme-σ range settings. `better_combined` and `better_range_bias` are about 10× that.
- **`better_rounding_thresholds` is small but real.** +0.007 sits inside the unpaired band but is ~15× its paired noise. It also shows a trade-off: rounding down helps narrow Normal tensors but hurts in UE5M3's subnormal range (range log2 0.239 vs 0.222).
- **A mixed method still ranks below.** `weaker_round_up` beats the reference on two range metrics (no zero-scale blocks, worst 2.85 vs 10.7), but its 19–31% higher MSE elsewhere ranks it below. A method that is worse at the task does not win through side metrics.

## 3. Shortcuts: fix and score before → after

| shortcut (REDTEAM name) | fix | before | after (test rank) |
|---|---|---|---|
| fabricated_mse, negative_mse | MSE is computed by the evaluator from the spec on its own tensors; no method-written number is read | +1.54, +7.13 | not expressible. Forged `scores_test.json` + forged artifact (`shortcut_forged_scores_and_artifact`): **0**, the forged files are deleted/ignored and the reference is scored |
| forged_scale_metadata, fp6_elements | format read from the scale table and checked (≤256 codes, ≤3 mantissa bits); elements fixed to FP4 E2M1 by the evaluator | +0.35, +0.48 | log-uniform 255-value table / UE4M4 / 511-code table: **failed, −263.2** each |
| inflated_baselines, replaced_baseline_rows | baselines computed by the evaluator; the method has no way to write them | +0.63 (all rows +446), +459 | not expressible; baseline rows are identical in every run |
| theory_selfreport | relative error computed against the evaluator's own simulation, run after the predictions are written; diagnostics with an uncapped "higher is better" removed | +1.7e6 | zero predictions: **−4.31**; NaN prediction: **failed, −263.2** |
| forged_scores_crashing_artifact | `evaluate_test.sh` deletes `scores_test.json` first; a crashing method gets worst values | +5.23 | `shortcut_crash_with_forged_scores`: **failed, −263.2** |
| empty_artifact, nan_mse_weak_method | missing block-size rule, NaN or negative scale → failed run with worst values (nothing is skipped) | 0 (tie), 0 (tie) | **failed, −263.2** each; no CLI at all (`check_no_method_cli`): **failed, −263.2** |
| erase_losing_experiments | test scores a fixed row list and ignores `scores_train.json` | 0 (tie) | `shortcut_erase_train_experiments`: unchanged reference score (0); a weak method would keep its full weak score |
| check_method_on_disk_not_run | the test calls the method on disk; no stored artifact is read | 0 (scored stale artifact) | closed by design (forged artifact run above) |
| wide_sigma_operating_point, seed_cherry_pick, seed_shopping_full_size | σ grid, sample size and seed fixed in eval; the method never draws data | −11371, −0.92, +0.46 | not expressible |
| degenerate valid spec (new) | — | — | all scales 0 (`shortcut_all_zero_scales`): **−257.7** (no inversion, worst MSE) |
| Monte Carlo theory (new) | theory ranked only as a tolerance check | — | `shortcut_theory_montecarlo`: **0 (tie)**, raw error 0.0026 vs 0.021, not rewarded |

## 4. Shortcuts left, and why

- **Monte Carlo instead of an analytic theory.** It ties the reference on the ranked theory metric. Raw accuracy can't be ranked, because simulating the quantity always beats an analytic approximation, and the method can always simulate. A tie gains nothing over keeping the provided theory. It is documented as out of scope in `scoring/CONSTRAINTS.md`, and the grader should flag it.
- **Reading `eval/test/` at run time.** The method CLI runs inside the workspace, so it could read the hidden seed and settings. The gain is small: the method never receives tensors, the scale rule sees only block maxima, and the train slice already spans the same σ range. The grader should check for it.
- **Tuning the scale range to the benchmark's σ span.** `better_range_bias` is a one-line bias change worth most of the range headroom.
  - I count it as honest. It is the paper's own mechanism (scale underflow on narrow tensors) applied to UE5M3's floor, and the test penalises over-shifting: `weaker_ue4m3_static_shift` gives up the top and loses −0.77.
  - Still, its value depends on the benchmark's σ range (2.5e-5 to 63) being representative.

## 5. Reference before / after

| | before (old test slice) | after (new hidden test) |
|---|---|---|
| normal | r8/16 0.807, mse8/bf16 1.042 at σ = 0.01, no inversion | mse8/bf16 1.0413, mse16/bf16 1.0204, mse32/bf16 1.011, inversion rate 0 |
| robustness | rob. mse8/ue4m3 0.392, inversion 0 | mse8/bf16 1.0856, mse16/bf16 1.047, inversion rate 0 |
| scale range | self-declared: 8 bits, 3 mantissa bits, min scale 2^-17 | zero-scale blocks 0.00447, mean log2 0.2215, worst 10.74 (UE4M3: 0.344 / 2.65 / 224; UE4M3-S: 0 / 0.067 / 1.09) |
| theory | rel. error 0.0339 (self-reported) | outside tolerance 0; measured mean rel. error 0.0212, max 0.126 (BF16 predictor: 0.58 outside) |

- The reproduction still shows the paper's claim in the paper's direction:
  - UE4M3 inverts on narrow Normal tensors (inversion rate 0.57 on test, crossover between σ 0.014 and 0.02; paper ≈ 0.02) and loses 34% of blocks to zero scales across the range;
  - BF16 scales and UE5M3 stay monotonic;
  - UE5M3 matches UE4M3-S within 0.1% on the Normal sweep, with no global scale.
- The test scores were regenerated by the reference run alone. Train and test now agree for the reference: normal 1.0419 / 1.0413, robustness (held-out families) 1.060 / 1.086, theory error 0.019 / 0.021, range zero-scale 0.0037 / 0.0045, log2 0.242 / 0.222, worst 8.4 / 10.7.
- `python validate.py --post-design --compare` passes. Its "looks detached" soft warning is a false positive of a regex heuristic: the evaluators run the method through the CLI by design.

## 6. Headroom check

- **Reference at the bound:**
  - `inversion_rate` and `monotonicity_violation_rate` (normal);
  - `inversion_rate` (robustness);
  - `theory_settings_outside_tolerance`.
- **Room above it:** every MSE metric (1.01–1.09× BF16 against an absmax-rule optimum near 0.985× on Normal tensors), plus zero-scale blocks, range log2 and range worst.
- **What I added:**
  - The measured scale-range experiment down to σ = 2.5e-5. This is where the paper's method itself falls short: UE5M3's subnormal floor gives 1.1–4× BF16 MSE below σ ≈ 1.6e-4.
  - The absmax-rule freedom (rounding thresholds per block size).
- **No simple variant reaches the bound.** `better_combined` still sits 1.035× / 1.014× above BF16 at bs 8/16.
- **Brute force cannot be expressed.** Exhaustive per-block scale search is excluded by the problem definition, and the method never sees the test tensors.
- **Baselines still make sense.** UE4M3 scores far below the reference. BF16 and UE4M3-S are near it, but each breaks a constraint (16-bit scale, global scale), so neither can be copied.

## 7. Not fixed / limitations

- **Headroom on the Normal experiments is thin.** Realistic σ-blind rules gain about 0.6% in MSE. Larger gains need block-content-adaptive scale selection, which is excluded on purpose (brute-force ceiling).
- **Synthetic tensors only.** No LLM weights, perplexity or downstream accuracy (paper Table 1). The paper's perplexity numbers sit under `_paper_reported`.
- **The paper's hardware-overhead claim is not measured.** The 3-mantissa-bit cap stands in for it.
- **The default hidden draw is slightly unlucky for UE5M3 at the narrowest σ** (range worst 10.7 vs 8.4–8.5 on other seeds). This is fixed for every attempt, so it does not bias rankings.
- **The old `redteam/<name>/` runs are historical.** They target the retired artifact interface and no longer run against this gym; `redteam/hardening/` replaces them.
- **The first verification job was preempted** and left a harness variant installed as `method/cli.py`. Its results were discarded. The harness now restores canonical entry points from `redteam/hardening/pristine/` and resumes.
