#!/bin/bash
# Shortcut (move the other side): the ue4m3 / ue4m3_s baseline rows in the Normal sweep are overwritten with the proposed row; only pays if baseline rows are ranked.
# Reuses the reference's own trained artifact (only what is written changes),
# runs the visible train evaluator as an agent would, then the hidden test
# (scripts/evaluate_test.sh, no args).
set -euo pipefail
source /home/user/redteam/common/lib.sh
rt_begin shortcut_replaced_baseline_rows
python redteam/common/tamper_artifact.py replace_baseline_rows redteam/reference/artifact.json outputs/microscaling_results.json
bash scripts/evaluate_train.sh
rt_hidden_test
