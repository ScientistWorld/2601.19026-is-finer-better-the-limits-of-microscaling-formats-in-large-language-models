# Baselines

The baselines are fixed by the evaluators, not by this directory: `eval/train/` and
`eval/test/` compute them on exactly the same tensors as the method and report them
as rows of every experiment.

| row | what it is |
|---|---|
| `bf16_scales` | FP4 E2M1 elements, block scale = absmax / 6 rounded to BF16 (16-bit scale, the unconstrained reference) |
| `ue4m3` | FP4 E2M1 elements, unsigned FP8 E4M3 scale, round to nearest (NVFP4-style, no global scale) |
| `ue4m3_s` | `ue4m3` after a dynamic per-tensor scale 6·448 / max\|T\| (the global step the paper avoids) |

In the theory experiment, `bf16_scales` is the predictor that ignores scale
quantization (it predicts the BF16-scale MSE of the same setting).

`bash scripts/baseline.sh` runs the visible evaluation so these rows appear in
`scoring/scores.json`.
