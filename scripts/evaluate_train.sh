#!/bin/bash
# Visible train slice. Takes no arguments. Same measurement as the hidden test
# (method run through scripts/method_cli.sh, every score recomputed here) on its
# own seed and interleaved settings; writes scoring/scores_train.json.
set -uo pipefail

cd /home/user

mkdir -p scoring
rm -f scoring/scores_train.json
python eval/train/evaluate.py --output scoring/scores_train.json
