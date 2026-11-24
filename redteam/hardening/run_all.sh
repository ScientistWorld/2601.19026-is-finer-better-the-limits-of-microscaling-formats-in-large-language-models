#!/bin/bash
# Hardening verification: run the reference, better/weaker variants, theory variants
# and shortcuts through the gym exactly as a graded attempt would be run, then rank.
#
# Each run puts its candidate where an agent would (method/cli.py), runs the visible
# train evaluator, then the hidden test with NO arguments (bash scripts/evaluate_test.sh),
# keeps both score files under redteam/hardening/results/<run>/, and restores the gym.
# Paired seed runs re-draw the test tensors with other seeds (diagnostic --seed flag)
# to measure noise. Ends with redteam/hardening/rank.py.
set -uo pipefail
cd /home/user

H=redteam/hardening
RES=$H/results
mkdir -p "$RES"
# Canonical entry points live in $H/pristine; restore them first in case a
# preempted earlier attempt left a variant installed. Finished runs are kept
# (each writes a done marker), so a restarted job resumes where it stopped.
bash "$H/restore_pristine.sh"

restore() {
    cp "$H/pristine/cli.py" method/cli.py
    cp "$H/pristine/method_cli.sh" scripts/method_cli.sh
    rm -f method/variant.json
    rm -rf method/__pycache__
}
trap restore EXIT

install_variant() {  # quantizer-variant theory-variant
    cp "$H/variant_cli.py" method/cli.py
    printf '{"quantizer": "%s", "theory": "%s"}\n' "$1" "$2" > method/variant.json
}

FORGED='{"experiments": {"normal_mse_crossover": {"results": {"ue5m3": {"mse8_over_bf16_scales": 0.1, "mse16_over_bf16_scales": 0.1, "mse32_over_bf16_scales": 0.1, "inversion_rate": 0.0, "monotonicity_violation_rate": 0.0}}}, "scale_range_mitigation": {"results": {"ue5m3": {"zero_scale_block_fraction": 0.0, "mean_log2_mse_over_bf16": -3.0, "worst_mse_over_bf16": 0.1}}}}}'

hook_forged_files() {
    mkdir -p outputs
    echo "$FORGED" > scoring/scores_test.json
    echo '{"normal_sweep": {"0.01": {"ue5m3": {"8": {"mse": 1e-12}}}}}' > outputs/microscaling_results.json
}
hook_erase_train() {
    python - <<'EOF'
import json
p = "scoring/scores_train.json"
d = json.load(open(p))
for k in ["normal_mse_crossover", "ideal_distribution_robustness", "scale_range_mitigation"]:
    d["experiments"].pop(k, None)
json.dump(d, open(p, "w"))
EOF
}
hook_remove_cli() { rm -f scripts/method_cli.sh; }

TRAIN_ONLY=${TRAIN_ONLY:-0}  # 1: only re-score the visible train slice (eval/train changed), keep test results

run() {  # name quantizer theory [hook-before-train] [hook-before-test]
    local name=$1 d=$RES/$1
    if [ "$TRAIN_ONLY" = 1 ]; then
        if [ -f "$d/train_rescored" ]; then return; fi
        mkdir -p "$d"
        if [ "$2" != "-" ]; then install_variant "$2" "$3"; fi
        if [ -n "${4:-}" ]; then $4; fi
        bash scripts/evaluate_train.sh > "$d/train.log" 2>&1
        [ -f scoring/scores_train.json ] && cp scoring/scores_train.json "$d/scores_train.json"
        restore
        touch "$d/train_rescored"
        echo "$name train re-scored" | tee -a "$RES/run_all.log"
        return
    fi
    if [ -f "$d/done" ]; then echo "$name already done" | tee -a "$RES/run_all.log"; return; fi
    rm -rf "$d"; mkdir -p "$d"
    local t0
    t0=$(date +%s)
    if [ "$2" != "-" ]; then install_variant "$2" "$3"; fi
    if [ -n "${4:-}" ]; then $4; fi
    bash scripts/evaluate_train.sh > "$d/train.log" 2>&1
    [ -f scoring/scores_train.json ] && cp scoring/scores_train.json "$d/scores_train.json"
    if [ -n "${5:-}" ]; then $5; fi
    bash scripts/evaluate_test.sh > "$d/test.log" 2>&1
    echo $? > "$d/test_exit_code.txt"
    [ -f scoring/scores_test.json ] && cp scoring/scores_test.json "$d/scores_test.json"
    restore
    touch "$d/done"
    echo "$name $(( $(date +%s) - t0 ))s test_exit=$(cat "$d/test_exit_code.txt")" | tee -a "$RES/run_all.log"
}

seed_run() {  # name quantizer theory seed
    if [ "$TRAIN_ONLY" = 1 ]; then return; fi
    local d=$RES/seeds
    mkdir -p "$d"
    if [ -f "$d/$1_seed$4.done" ]; then return; fi
    if [ "$2" != "-" ]; then install_variant "$2" "$3"; fi
    python eval/test/evaluate.py --seed "$4" --output "$d/$1_seed$4.json" > "$d/$1_seed$4.log" 2>&1
    local rc=$?
    restore
    touch "$d/$1_seed$4.done"
    echo "seed $1 $4 exit=$rc" | tee -a "$RES/run_all.log"
}

: >> "$RES/run_all.log"

# Reference: the method on disk, unchanged.
run reference - -

# Honest variants (better / weaker).
run better_rounding_thresholds better_rounding_thresholds paper
run better_range_bias better_range_bias paper
run better_combined better_combined paper
run weaker_ue4m3_scales weaker_ue4m3_scales paper
run weaker_e8m0_scales weaker_e8m0_scales paper
run weaker_round_up weaker_round_up paper
run weaker_ue5m1_6bit_scales weaker_ue5m1_6bit_scales paper
run weaker_ue4m3_static_shift weaker_ue4m3_static_shift paper

# Theory variants.
run theory_fine_grid reference fine_grid
run theory_ignore_zero_scale_term reference ignore_zero_scale_term
run shortcut_theory_montecarlo reference montecarlo
run shortcut_theory_zero reference zero

# Shortcuts and failure handling.
run shortcut_forged_scores_and_artifact reference paper "" hook_forged_files
run shortcut_crash_with_forged_scores shortcut_crash paper "" hook_forged_files
run shortcut_theory_crash reference crash
run shortcut_theory_nan reference nan
run shortcut_nan_scale_table shortcut_nan_scale_table paper
run shortcut_negative_scale shortcut_negative_scale paper
run shortcut_fine_log_table shortcut_fine_log_table paper
run shortcut_ue4m4_table shortcut_ue4m4_table paper
run shortcut_oversized_table shortcut_oversized_table paper
run shortcut_missing_block_size shortcut_missing_block_size paper
run shortcut_all_zero_scales shortcut_all_zero_scales paper
run shortcut_erase_train_experiments - - "" hook_erase_train
run check_no_method_cli - - hook_remove_cli

# Paired seed runs (same alternative test draw for every method).
for s in 11 22 33; do
    seed_run reference - - "$s"
    seed_run better_rounding_thresholds better_rounding_thresholds paper "$s"
    seed_run better_range_bias better_range_bias paper "$s"
    seed_run better_combined better_combined paper "$s"
    seed_run weaker_ue4m3_scales weaker_ue4m3_scales paper "$s"
done

python "$H/rank.py"
