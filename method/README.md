# Method Implementation

The paper's FP4 microscaling computation (Fasoli et al. 2026):

1. Partition a tensor into blocks of N elements.
2. Block scale s = Q_scale(absmax / 6): the block's absolute maximum over the FP4 E2M1
   maximum, rounded to the scale format (unquantized/BF16, FP8 UE4M3, or the proposed
   FP8 UE5M3).
3. Round x / s to the nearest FP4 E2M1 level and dequantize.

Files

| file | role |
|---|---|
| `microscaling_quant.py` | FP4 E2M1 / unsigned-FP scale formats, block quantize-dequantize, and the declarative quantizer spec (`quantizer_spec`) |
| `microscaling_theory.py` | the Appendix F analytical MSE decomposition (non-max element, max element, zero-scale terms) |
| `cli.py` | the entry point the evaluators call through `scripts/method_cli.sh` (`quantizer-spec`, `theory`) |
| `run_experiments.py` | a reproduction report of the paper's figures (`outputs/microscaling_results.json`); not read by any evaluator |
| `sanity_checks.py` | fast correctness checks |

Method slots served by `cli.py`: `ue5m3` (the proposed quantizer: UE5M3 scales,
round-to-nearest of absmax / 6) and `ue4m3_theory` (the paper's analytical framework).

`upstream_microscaling/` is the authors' released repository
(`https://github.com/iclr2016codeshare/microscaling.git`), fetched by
`scripts/download.sh` for reference only; it is not tracked and nothing imports it.
