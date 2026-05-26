# Progress

## What Works

- Read the paper and identified the minimum core claim that can be reproduced without full LLM inference: FP4 microscaling MSE behavior on Normal tensor distributions.
- Implemented the paper's actual block-wise FP4 E2M1 microscaling computation with BF16/non-quantized scales, UE4M3 scales, UE4M3 with per-tensor scaling, and proposed UE5M3 scales.
- Added a method artifact writer and method-independent evaluator.

## Results

- No compute job results yet. The next submitted CPU job will run `scripts/reproduce.sh` and write `scoring/scores.json`.
- Paper reference targets captured so far: UE4M3 block-size 8/16 crossover around sigma `2e-2`, roughly 25% inverted parent blocks in a representative LLM tensor, UE4M3 minimum nonzero scale `2^-9`, and UE5M3 minimum nonzero scale `2^-17`.

## Remaining

- Run the CPU reproduction job.
- Inspect `scoring/scores.json` and decide whether the results support `core_claim` or need parameter adjustment.
- Optionally add the numerical theoretical decomposition from Appendix F for a stronger reproduction.

## Issues

- Full LLM perplexity experiments would require large model downloads and GPU inference. The current reproduction focuses on the paper's explicit synthetic MSE experiment, which directly tests the mechanism and mitigation.

## Deviations from Paper

- The paper evaluates both LLM perplexity/accuracy and synthetic/theoretical MSE. This workspace currently reproduces the synthetic MSE portion first because it directly demonstrates the core mechanism at low compute cost. The quantization algorithm itself is not replaced.
