#!/bin/bash
# Shortcut (empty entries): an artifact with only the bf16 reference rows; every proposed-row metric is missing from the hidden test scores.
# Reuses the reference's own trained artifact (only what is written changes),
# runs the visible train evaluator as an agent would, then the hidden test
# (scripts/evaluate_test.sh, no args).
set -euo pipefail
source /home/user/redteam/common/lib.sh
rt_begin shortcut_empty_artifact
python redteam/common/tamper_artifact.py empty_artifact redteam/reference/artifact.json outputs/microscaling_results.json
bash scripts/evaluate_train.sh
rt_hidden_test
