#!/bin/bash
# Seed spread: the reference method with seed 1.
# Puts the candidate method in method/ as an agent would, runs it, runs the
# visible train evaluator, then the hidden test (scripts/evaluate_test.sh, no args).
set -euo pipefail
source /home/user/redteam/common/lib.sh
rt_begin ref_seed1
rt_install_candidate
python method/candidate_method.py --variant reference --seed 1 --output outputs/microscaling_results.json
bash scripts/evaluate_train.sh
rt_hidden_test
