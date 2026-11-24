#!/bin/bash
# Development evaluation: scores the method on disk on the visible train slice and
# writes scoring/scores.json (same content as scripts/evaluate_train.sh produces).
#
# The method is run only through scripts/method_cli.sh; nothing here imports
# method/. Every number is computed by the evaluator from the method's quantizer
# spec and theory predictions. See briefing/evaluation.md.
set -uo pipefail

cd /home/user

mkdir -p scoring
rm -f scoring/scores.json
python eval/train/evaluate.py --output scoring/scores.json
