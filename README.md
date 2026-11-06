# Is Finer Better? The Limits of Microscaling Formats in Large Language Models

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2601.19026"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2601.19026-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2601.19026](https://arxiv.org/abs/2601.19026) |
|:---|:---|
| **Domain** | LLM quantization / numerical formats |
| **TL;DR** | The paper shows that smaller FP4 microscaling blocks can be worse when scale quantization lacks dynamic range, and proposes FP8 UE5M3 scales as a hardware-friendly mitigation. |

## Summary

The paper studies FP4 microscaling, where each small block of tensor elements shares a scale. It finds that quantizing those scales to FP8 UE4M3 can make narrow distributions behave anomalously: block size 8 may have higher error than block size 16. The authors explain the effect with a theoretical MSE decomposition and propose unsigned FP8 E5M3 scales, which preserve mantissa width while expanding dynamic range.

## Problem

How can very-low-precision block quantization preserve accuracy when tensor blocks contain small-magnitude values? The benchmark asks whether a quantization system can keep reconstruction error low as block granularity changes, especially for narrow tensor distributions that are common in language-model weights and activations.

## The paper's method

The paper analyzes a counterintuitive failure mode in FP4 microscaling quantization: decreasing block size can increase error when the shared block scales are themselves quantized to a narrow-range FP8 format. It then proposes an unsigned FP8 E5M3 scale format that keeps 8 scale bits and 3 mantissa bits while greatly extending the scale dynamic range.

## Key results of the paper

- FP4 with UE4M3 scales shows an MSE crossover around sigma `2e-2` for block sizes 8 and 16.
- About 25% of parent blocks in a representative LLM tensor show higher MSE at block size 8 than 16 under UE4M3 scales.
- UE5M3 lowers the minimum nonzero scale from `2^-9` to `2^-17` while keeping 8 scale bits and 3 mantissa bits.

## Run it

```bash
pip install sciworld
sw research 2601.19026 --mode innovate --agent claude-code
sw evaluate 2601.19026
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

