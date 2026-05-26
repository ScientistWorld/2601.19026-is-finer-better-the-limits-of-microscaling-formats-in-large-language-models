# Method Implementation

This directory contains a compact implementation of the paper's FP4
microscaling computation. The core path is:

1. Partition a tensor into fixed-size blocks.
2. Compute each block's absmax scale divided by the FP4 E2M1 maximum value 6.
3. Quantize scales to BF16-like unquantized values, FP8 UE4M3, or the proposed FP8 UE5M3.
4. Quantize normalized elements to FP4 E2M1 levels and dequantize.
5. Measure MSE trends across block sizes and scale formats.

`upstream_microscaling/` is the authors' released repository, cloned from
`https://github.com/iclr2016codeshare/microscaling.git` for reference.
