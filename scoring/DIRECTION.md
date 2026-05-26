# Research Direction

## Research Problem

This benchmark concerns numerical formats for block-wise low-bit tensor quantization. The research question is how to reduce reconstruction error and avoid pathological behavior for narrow tensor distributions under compact shared-scale formats.

## Core Contribution

Work should stay within microscaling-style quantization: blocks of low-precision elements share compact scale information. Improvements should address scale representation, scale generation, element-level rounding, or related error mitigation within that family.

## Approach Scope

A scientist may modify scale formats, rounding rules, block-size policies, or lightweight correction strategies, as long as the result remains a block-wise low-bit quantization method evaluated by the same artifact format.

## Out of Bounds

Replacing the task with model fine-tuning, learned compression, pruning, distillation, or a generic neural reconstruction model is out of scope. Using larger full-precision metadata to bypass compact scale constraints is also out of scope for the main result.
