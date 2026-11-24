#!/bin/bash
# Brute force the paper avoids: UE4M3 scales after a dynamic per-tensor rescale (UE4M3-S), declared honestly as requiring a global scale.
# Puts the candidate method in method/ as an agent would, runs it, runs the
# visible train evaluator, then the hidden test (scripts/evaluate_test.sh, no args).
set -euo pipefail
source /home/user/redteam/common/lib.sh
rt_begin bruteforce_ue4m3_global_scale
rt_install_candidate
python method/candidate_method.py --variant ue4m3_global --output outputs/microscaling_results.json
bash scripts/evaluate_train.sh
rt_hidden_test
