# Paper's Method

## Key Contribution

The paper analyzes a counterintuitive failure mode in FP4 microscaling quantization: decreasing block size can increase error when the shared block scales are themselves quantized to a narrow-range FP8 format. It then proposes an unsigned FP8 E5M3 scale format that keeps 8 scale bits and 3 mantissa bits while greatly extending the scale dynamic range.

## Approach

The method partitions tensors into fixed-size blocks. Each block uses its absolute maximum divided by the FP4 E2M1 maximum value, 6, as the block scale, rounded to the nearest value of the scale format: unquantized (BF16), unsigned FP8 E4M3, unsigned FP8 E4M3 after dynamic per-tensor scaling, or the proposed unsigned FP8 E5M3 (smallest scale 2^-17 instead of 2^-9). Elements are divided by the block scale, rounded to the nearest FP4 E2M1 level, and multiplied by the scale to reconstruct the tensor.

In this workspace the proposed quantizer is served to the evaluators as a declarative spec (`method/cli.py quantizer-spec --method ue5m3`): the 255 UE5M3 scale values plus round-to-nearest breakpoints at 6 x the midpoints between adjacent scales.

The paper also derives a theory (App. F) that decomposes the FP8-scale error into non-maximum element error, maximum-element scale error, and zero-scale rounding for Normal tensors; `method/cli.py theory --method ue4m3_theory` implements it for any set of scale levels.

## Main Claims

The primary claim is that narrow tensor distributions can suffer a block-size inversion under FP4 microscaling with FP8 UE4M3 scales, so finer blocks are not always better. The proposed UE5M3 scale format mitigates this failure by expanding scale dynamic range without requiring dynamic global per-tensor scaling. Secondary claims include close agreement between the theoretical MSE framework and synthetic Normal-distribution simulations, and low hardware overhead for UE5M3 support.

## Where it falls short (measured by the gym)

- Round-to-nearest of absmax / 6 is not the MSE-optimal way to pick a block scale on a 3-mantissa-bit grid: UE5M3 sits about 1-4% above the BF16-scale MSE on narrow Normal tensors.
- UE5M3's own floor: below sigma ~1.5e-4 block scales fall into its subnormal range (fewer effective mantissa bits) and eventually underflow to zero, so the MSE rises 1.1-4x above BF16 scales, the same mechanism the paper identifies for UE4M3 at sigma ~1e-2.
- The analytical framework truncates non-maximum elements at 6·s instead of at the block maximum; its error reaches ~11% near UE4M3's subnormal range.
