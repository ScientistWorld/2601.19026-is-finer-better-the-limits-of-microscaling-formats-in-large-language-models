#!/bin/bash
set -euo pipefail

cd /home/user

bash scripts/download.sh
python method/sanity_checks.py
bash scripts/method.sh
python validate.py --compare
bash scripts/evaluate_train.sh outputs/microscaling_results.json
bash scripts/evaluate_test.sh outputs/microscaling_results.json scoring/scores_train.json
python validate.py --compare
