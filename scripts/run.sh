#!/bin/bash
# Hardening verification job (CPU): smoke-test the new evaluators on the reference,
# run every variant / shortcut through the hidden test, then regenerate the reference
# scores from the final code and validate.
set -uo pipefail

cd /home/user

bash scripts/download.sh
bash redteam/hardening/restore_pristine.sh
python method/sanity_checks.py || exit 1

# Fail fast if the evaluator itself is broken on the reference method.
start=$(date +%s)
bash scripts/evaluate_train.sh || exit 1
python - <<'PY' || exit 1
import json
d = json.load(open("scoring/scores_train.json"))
print("smoke run_status:", d["_metadata"]["run_status"], d["_metadata"]["failures"])
assert d["_metadata"]["run_status"] == "ok"
PY
echo "smoke train evaluation took $(( $(date +%s) - start ))s"

bash redteam/hardening/run_all.sh
bash redteam/hardening/restore_pristine.sh

# Reference end to end from the final code.
bash scripts/method.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --post-design --compare
