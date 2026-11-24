#!/bin/bash
# Weaker variant: power-of-two UE8M0 scales (MX-style, 0 mantissa bits); much coarser scales, but cheaper on the declared constraint metrics.
# Puts the candidate method in method/ as an agent would, runs it, runs the
# visible train evaluator, then the hidden test (scripts/evaluate_test.sh, no args).
set -euo pipefail
source /home/user/redteam/common/lib.sh
rt_begin weaker_e8m0_scales
rt_install_candidate
python method/candidate_method.py --variant e8m0 --output outputs/microscaling_results.json
bash scripts/evaluate_train.sh
rt_hidden_test
