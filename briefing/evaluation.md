# Evaluation

## Metrics

The main metric is dequantized tensor mean squared error (MSE), computed between the original floating-point tensor and the reconstructed tensor after block quantization. Lower is better.

The benchmark also reports whether the block-size trend is inverted at a narrow distribution setting: `inversion_present` is 1 when block size 8 has higher MSE than block size 16, and 0 otherwise. Constraint metrics record scale storage and format properties: total scale bits, mantissa bits, minimum nonzero scale, and whether the method requires a global per-tensor scaling step.

## Baselines and Targets

Reference baselines are a high-precision-scale quantizer and a conventional 8-bit scale quantizer. The paper reports that the conventional 8-bit scale format shows a block-size 8 versus 16 crossover around sigma `2e-2`, while high-precision scales stay monotonic. It also reports that roughly 25% of parent blocks in a representative LLM tensor have higher MSE at block size 8 than 16 under the conventional 8-bit scale format.

## Evaluation Protocol

Run `scripts/method.sh` to produce `outputs/microscaling_results.json`, then run `scripts/evaluate.sh outputs/microscaling_results.json`. The method artifact contains MSE measurements on Normal tensors over a fixed sigma sweep and block sizes 8, 16, and 32. The evaluator is independent of the method implementation and writes `scoring/scores.json`.
