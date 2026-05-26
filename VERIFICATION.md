# Verification Report

## Initial Assessment

The workspace started at milestone `secondary_claims`, and that claim remains justified. The implementation contains the paper's actual FP4 microscaling computation and analytical MSE decomposition rather than a surrogate model. The current scores are plausible for the reproduced synthetic/theory subset: compact 8-bit scales show the finer-block inversion, the mitigated 8-bit scale range removes it without global scaling, and the theory calculation aligns with simulation.

## Issues Found

- Minor: The reproduction scope is intentionally narrower than the full paper. It covers the synthetic MSE crossover, ideal-distribution robustness, scale-range constraint, and analytical decomposition claims, but not the full LLM perplexity/accuracy experiments.
- Minor: A few `reference.json` values for figure-derived relative MSE quantities are normalized/directional anchors because the paper does not publish exact table values for those curves. The primary scored quantities still come from generated artifacts, and the paper-reported scale limits and qualitative crossover claims are represented.
- Cosmetic: Generated `__pycache__/` directories were present under source directories after local validation.

## Fixes Applied

- Confirmed `briefing/problem.md`, `briefing/evaluation.md`, and `scoring/EXPERIMENTS.md` are method-agnostic enough for from-scratch agents.
- Confirmed `eval/` reads method-produced JSON artifacts and does not import from `method/`; train/test evaluators are independent and use matching method keys.
- Confirmed `scripts/download.sh` is self-contained for this no-download reproduction, and committed code does not depend on `shared/`.
- Ran `python validate.py --compare`; `reference.json`, `scores.json`, `scores_train.json`, and `scores_test.json` all pass structural and comparison validation.
- Removed generated `__pycache__/` directories from the workspace source tree.

## Final Judgment

The workspace is ready to serve as a research gym for the reproduced subset. Improve-mode agents can run the reproduced method and compare against the existing scores, and from-scratch agents can use the method-agnostic problem, data, and evaluation interface without importing from `method/`. The main limitation is scope: the environment reproduces the synthetic MSE, robustness, scale-constraint, and analytical decomposition claims, not the paper's full LLM perplexity/accuracy suite.

- Milestone: secondary_claims
- Ready for gym use: yes
- Confidence: high
- Key limitation: synthetic/theory reproduction only; full LLM experiments are not included.
