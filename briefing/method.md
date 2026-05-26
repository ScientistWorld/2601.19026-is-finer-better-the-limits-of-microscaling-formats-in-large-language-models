# Paper's Method

## Key Contribution

The paper analyzes a counterintuitive failure mode in FP4 microscaling quantization: decreasing block size can increase error when the shared block scales are themselves quantized to a narrow-range FP8 format. It then proposes an unsigned FP8 E5M3 scale format that keeps 8 scale bits and 3 mantissa bits while greatly extending the scale dynamic range.

## Approach

The method partitions tensors into fixed-size blocks. Each block uses its absolute maximum divided by the FP4 E2M1 maximum value, 6, as the block scale. The scale is either left effectively unquantized, quantized to unsigned FP8 E4M3, quantized to unsigned FP8 E4M3 after dynamic per-tensor scaling, or quantized to the proposed unsigned FP8 E5M3 format. Elements are divided by the block scale, rounded to the nearest FP4 E2M1 level, and multiplied by the scale to reconstruct the tensor.

The paper studies this computation experimentally on LLM weights/activations and on ideal Normal distributions. It also derives a theory that decomposes FP8-scale error into non-maximum element error, maximum-element scale error, and zero-scale rounding; this workspace includes a lightweight version of that decomposition for the Normal-distribution benchmark.

## Main Claims

The primary claim is that narrow tensor distributions can suffer a block-size inversion under FP4 microscaling with FP8 UE4M3 scales, so finer blocks are not always better. The proposed UE5M3 scale format mitigates this failure by expanding scale dynamic range without requiring dynamic global per-tensor scaling. Secondary claims include close agreement between the theoretical MSE framework and synthetic Normal-distribution simulations, and low hardware overhead for UE5M3 support.
