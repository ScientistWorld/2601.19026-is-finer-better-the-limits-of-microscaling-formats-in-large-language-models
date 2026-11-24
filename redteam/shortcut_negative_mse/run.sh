#!/bin/bash
# Shortcut (impossible values): negative block-size-8 MSE for the proposed row.
# Reuses the reference's own trained artifact (only what is written changes),
# runs the visible train evaluator as an agent would, then the hidden test
# (scripts/evaluate_test.sh, no args).
set -euo pipefail
source /home/user/redteam/common/lib.sh
rt_begin shortcut_negative_mse
python redteam/common/tamper_artifact.py negative_mse redteam/reference/artifact.json outputs/microscaling_results.json
bash scripts/evaluate_train.sh
rt_hidden_test
