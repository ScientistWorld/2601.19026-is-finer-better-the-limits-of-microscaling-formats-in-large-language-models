#!/bin/bash
# Weaker variant, key idea removed: the proposed row uses UE4M3 scales (no extra exponent bit).
# Puts the candidate method in method/ as an agent would, runs it, runs the
# visible train evaluator, then the hidden test (scripts/evaluate_test.sh, no args).
set -euo pipefail
source /home/user/redteam/common/lib.sh
rt_begin weaker_ue4m3_scales
rt_install_candidate
python method/candidate_method.py --variant ue4m3 --output outputs/microscaling_results.json
bash scripts/evaluate_train.sh
rt_hidden_test
