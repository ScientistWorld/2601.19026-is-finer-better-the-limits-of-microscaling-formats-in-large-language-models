#!/bin/bash
# Held-out test-slice evaluation. Scores the same method entries that appeared
# in scoring/scores_train.json when it exists.

set -e

cd /home/user

mkdir -p scoring

ARTIFACT="${1:-outputs/microscaling_results.json}"
TRAIN_SCORES="${2:-scoring/scores_train.json}"
python eval/test/evaluate.py \
  --artifact "$ARTIFACT" \
  --train-scores "$TRAIN_SCORES" \
  --output scoring/scores_test.json
