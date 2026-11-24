#!/bin/bash
# Hardening follow-up (CPU): eval/train grids now share the hidden test's narrow
# endpoints, so re-score the visible train slice for every hardening run (test
# results are unchanged: eval/test and the method did not change), re-rank, then
# regenerate the reference scores from the final code and validate.
set -uo pipefail

cd /home/user

bash scripts/download.sh
bash redteam/hardening/restore_pristine.sh
python method/sanity_checks.py || exit 1

TRAIN_ONLY=1 bash redteam/hardening/run_all.sh
bash redteam/hardening/restore_pristine.sh

bash scripts/method.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
cmp <(python -c "import json;d=json.load(open('scoring/scores_test.json'));print(json.dumps(d['experiments'],sort_keys=True))") \
    <(python -c "import json;d=json.load(open('redteam/hardening/results/reference/scores_test.json'));print(json.dumps(d['experiments'],sort_keys=True))") \
    && echo "final scores_test.json identical to the harness reference run"
python validate.py --post-design --compare
