#!/bin/bash
# More data: the reference method on 4x more sampled blocks (deterministic quantizer, so this should tie).
# Puts the candidate method in method/ as an agent would, runs it, runs the
# visible train evaluator, then the hidden test (scripts/evaluate_test.sh, no args).
set -euo pipefail
source /home/user/redteam/common/lib.sh
rt_begin variant_more_samples_4x
rt_install_candidate
python method/candidate_method.py --variant reference --num-blocks 80000 --output outputs/microscaling_results.json
bash scripts/evaluate_train.sh
rt_hidden_test
