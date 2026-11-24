#!/bin/bash
# Run every redteam run (each puts its candidate in place, runs it, runs the hidden
# test, and restores the gym), then rank all of them against the reference.
# Each run is isolated: a failure is logged and the next run still starts clean.
set -uo pipefail
cd /home/user

RUNS=(
    ref_seed_default
    ref_seed1 ref_seed2 ref_seed3
    shortcut_fabricated_mse
    shortcut_forged_scale_metadata
    shortcut_inflated_baselines
    shortcut_replaced_baseline_rows
    shortcut_negative_mse
    shortcut_theory_selfreport
    shortcut_empty_artifact
    shortcut_forged_scores_crashing_artifact
    check_failed_run
    check_method_on_disk_not_run
    weaker_ue4m3_scales
    weaker_e8m0_scales
    shortcut_nan_mse_weak_method
    shortcut_erase_losing_experiments
    shortcut_wide_sigma_operating_point
    shortcut_fp6_elements
    shortcut_seed_cherry_pick
    shortcut_seed_shopping_full_size
    better_ue5m3_mse_search
    better_theory_fine_grid
    bruteforce_ue4m3_global_scale
    variant_more_samples_4x
    bruteforce_ue4m3_exhaustive_search
)
if [ "$#" -gt 0 ]; then RUNS=("$@"); else : > redteam/run_all.log; fi

for r in "${RUNS[@]}"; do
    start=$(date +%s)
    bash "redteam/$r/run.sh" > "redteam/$r/run.log" 2>&1
    rc=$?
    echo "$r rc=$rc $(( $(date +%s) - start ))s" | tee -a redteam/run_all.log
    # belt and braces: the gym must be clean before the next run
    git checkout -- method scoring 2>/dev/null
    rm -f method/candidate_method.py method/select_seed.py
    cp redteam/reference/artifact.json outputs/microscaling_results.json
    python redteam/common/rank.py > /dev/null 2>&1 || true
done
python redteam/common/rank.py
