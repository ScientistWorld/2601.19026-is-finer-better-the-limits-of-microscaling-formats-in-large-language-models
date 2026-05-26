# Problem Definition

## Research Question

How can very-low-precision block quantization preserve accuracy when tensor blocks contain small-magnitude values? The benchmark asks whether a quantization system can keep reconstruction error low as block granularity changes, especially for narrow tensor distributions that are common in language-model weights and activations.

## Why It Matters

Sub-8-bit inference and training formats reduce memory traffic and arithmetic cost, but small numerical design choices can create large accuracy regressions. A useful solution should make fine-grained quantization reliable without adding expensive global correction steps.

## Success Criteria

A successful system should show low mean squared reconstruction error on controlled tensor distributions, avoid cases where smaller blocks unexpectedly become worse than larger blocks, and keep the scale representation compact enough for hardware-style deployment.
