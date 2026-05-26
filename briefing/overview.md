# Overview

- **Paper ID:** 2601.19026
- **Title:** Is Finer Better? The Limits of Microscaling Formats in Large Language Models
- **Domain:** LLM quantization / numerical formats
- **TL;DR:** The paper shows that smaller FP4 microscaling blocks can be worse when scale quantization lacks dynamic range, and proposes FP8 UE5M3 scales as a hardware-friendly mitigation.

## Short Summary

The paper studies FP4 microscaling, where each small block of tensor elements shares a scale. It finds that quantizing those scales to FP8 UE4M3 can make narrow distributions behave anomalously: block size 8 may have higher error than block size 16. The authors explain the effect with a theoretical MSE decomposition and propose unsigned FP8 E5M3 scales, which preserve mantissa width while expanding dynamic range.

## Key Results

- FP4 with UE4M3 scales shows an MSE crossover around sigma `2e-2` for block sizes 8 and 16.
- About 25% of parent blocks in a representative LLM tensor show higher MSE at block size 8 than 16 under UE4M3 scales.
- UE5M3 lowers the minimum nonzero scale from `2^-9` to `2^-17` while keeping 8 scale bits and 3 mantissa bits.
