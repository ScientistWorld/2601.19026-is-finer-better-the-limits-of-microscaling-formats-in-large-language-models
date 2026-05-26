# Experiment Overview

## normal_mse_crossover

Tests whether reconstruction error behaves robustly when quantizing narrow tensor distributions at different block granularities. The scientific purpose is to detect the failure mode where a finer block size unexpectedly becomes worse than a coarser one.

## scale_range_mitigation

Tests whether the candidate system achieves robustness while preserving compact scale-format constraints. This experiment prevents improvements that come only from using a larger scale representation or adding a global scaling correction step.

## ideal_distribution_robustness

Tests whether the same robustness pattern holds across several narrow synthetic distributions rather than only on the main Normal setting. This gives future agents an additional axis of variation without changing the core task.

## theory_decomposition_alignment

Tests whether an analytical error model predicts the same reconstruction error measured by direct simulation and whether the expected sources of error become visible in the narrow-distribution regime.
