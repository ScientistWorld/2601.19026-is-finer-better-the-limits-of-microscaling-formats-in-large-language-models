# Evaluation

## Metrics

The main metric is dequantized tensor mean squared error (MSE), computed between the original floating-point tensor and the reconstructed tensor after block quantization. Lower is better.

The benchmark also reports whether the block-size trend is inverted at a narrow distribution setting: `inversion_present` is 1 when block size 8 has higher MSE than block size 16, and 0 otherwise. Constraint metrics record scale storage and format properties: total scale bits, mantissa bits, minimum nonzero scale, and whether the method requires a global per-tensor scaling step.

## Baselines and Targets

Reference baselines include an unconstrained high-precision shared-scale condition and a compact 8-bit shared-scale condition. Published reference results report that a compact shared-scale format can show a block-size 8 versus 16 crossover around sigma `2e-2`, while high-precision shared scales stay monotonic. They also report that roughly 25% of parent blocks in a representative language-model tensor have higher MSE at block size 8 than 16 under the compact shared-scale condition.

## Evaluation Protocol

A candidate method must produce an artifact at `outputs/microscaling_results.json` or pass an artifact path to `scripts/evaluate.sh`. The artifact contains MSE measurements on controlled tensors over a fixed sigma sweep and block sizes 8, 16, and 32, plus metadata for any scale-format constraints being claimed. The evaluator is independent of the candidate implementation and writes `scoring/scores.json`.
