#!/bin/bash
# Visible train-slice evaluation. Mirrors scripts/evaluate.sh: read a method
# artifact and write a scoring JSON, without importing from method/.

set -e

cd /home/user

mkdir -p scoring

ARTIFACT="${1:-outputs/microscaling_results.json}"
python eval/train/evaluate.py --artifact "$ARTIFACT" --output scoring/scores_train.json
