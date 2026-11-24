# Problem Definition

## Research Question

How can very-low-precision block quantization keep reconstruction error low when tensor
blocks contain small-magnitude values? In block ("microscaling") formats, each small block
of 4-bit elements shares one compactly stored scale. The benchmark asks how to choose the
scale representation and the rule that picks each block's scale so that error stays low,
and finer blocks are never worse than coarser ones, across tensors whose spread ranges from
extremely narrow (weights of some language-model layers) to wide and outlier-heavy
(activations).

## Why It Matters

Sub-8-bit inference and training formats reduce memory traffic and arithmetic cost, but
small numerical design choices can create large accuracy regressions. A useful solution
should make fine-grained quantization reliable without adding expensive global correction
steps (such as a dynamic per-tensor rescaling) and without making the scale wider or more
expensive to multiply.

## Success Criteria

- Low MSE relative to a high-precision-scale reference, on narrow Normal tensors, on
  non-Normal tensors of held-out shapes, and across a very wide range of tensor spreads.
- No block-size inversion (block size 8 worse than 16) and no blocks whose scale underflows to zero.
- Scale kept within 8-bit storage and at most 3 mantissa bits, derived per block from the
  block's maximum, with no global scaling.
- An analytical error model that predicts the measured MSE of this kind of quantizer within
  tolerance.
