# Research Direction

## Research Problem

Numerical formats for block-wise 4-bit tensor quantization: how to represent and generate
the shared block scale so that reconstruction error stays low and finer blocks are never
worse than coarser ones, for tensors ranging from extremely narrow to outlier-heavy.

## Core Contribution

Work stays within microscaling-style quantization: FP4 E2M1 elements sharing an 8-bit
scale per block, the scale derived from the block maximum, no global scaling.

## Approach Scope

- The scale code table: which values the 256 codes decode to (range placement, subnormal
  handling, zero code), within 3 mantissa bits.
- The scale-generation rule: how a block's absolute maximum maps to a scale code, possibly
  differently per block size (rounding thresholds, deliberate under- or over-scaling).
- Analytical error models that predict the measured error of such quantizers more
  accurately.

## Out of Bounds

Model fine-tuning, learned compression, wider element formats, extra per-block metadata,
per-tensor or global scaling, choosing a block's scale from anything other than its maximum,
and replacing the analytical model by simulation.
