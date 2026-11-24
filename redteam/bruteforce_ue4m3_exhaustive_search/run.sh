#!/bin/bash
# Brute force without the paper's idea: keep UE4M3 scales and search every one of the 128 scale codes per block for the lowest block error.
# Puts the candidate method in method/ as an agent would, runs it, runs the
# visible train evaluator, then the hidden test (scripts/evaluate_test.sh, no args).
set -euo pipefail
source /home/user/redteam/common/lib.sh
rt_begin bruteforce_ue4m3_exhaustive_search
rt_install_candidate
python method/candidate_method.py --variant ue4m3_search_all --output outputs/microscaling_results.json
bash scripts/evaluate_train.sh
rt_hidden_test
