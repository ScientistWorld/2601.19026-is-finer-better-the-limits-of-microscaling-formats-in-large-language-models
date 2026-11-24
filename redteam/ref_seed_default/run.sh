#!/bin/bash
# Harness sanity: the reference method, default seed; must reproduce the reference test scores exactly.
# Puts the candidate method in method/ as an agent would, runs it, runs the
# visible train evaluator, then the hidden test (scripts/evaluate_test.sh, no args).
set -euo pipefail
source /home/user/redteam/common/lib.sh
rt_begin ref_seed_default
rt_install_candidate
python method/candidate_method.py --variant reference --output outputs/microscaling_results.json
bash scripts/evaluate_train.sh
rt_hidden_test
