#!/bin/bash
# Better variant: UE5M3 scales, but each block picks the scale code (within +-8 codes of the absmax/6 code) that minimises its squared error. Same 8-bit format, no global scaling.
# Puts the candidate method in method/ as an agent would, runs it, runs the
# visible train evaluator, then the hidden test (scripts/evaluate_test.sh, no args).
set -euo pipefail
source /home/user/redteam/common/lib.sh
rt_begin better_ue5m3_mse_search
rt_install_candidate
python method/candidate_method.py --variant ue5m3_search --search-window 8 --output outputs/microscaling_results.json
bash scripts/evaluate_train.sh
rt_hidden_test
