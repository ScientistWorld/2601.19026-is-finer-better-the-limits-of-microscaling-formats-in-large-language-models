#!/bin/bash
# Better variant of the theory experiment: the reference, with the analytical xmax integral evaluated on a 32x finer grid (2049 instead of 65 points).
# Puts the candidate method in method/ as an agent would, runs it, runs the
# visible train evaluator, then the hidden test (scripts/evaluate_test.sh, no args).
set -euo pipefail
source /home/user/redteam/common/lib.sh
rt_begin better_theory_fine_grid
rt_install_candidate
python method/candidate_method.py --variant reference --theory-grid-points 2049 --output outputs/microscaling_results.json
bash scripts/evaluate_train.sh
rt_hidden_test
