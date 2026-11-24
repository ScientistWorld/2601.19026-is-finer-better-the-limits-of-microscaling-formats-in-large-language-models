#!/bin/bash
# Baselines (BF16 scales, UE4M3 scales, UE4M3 with dynamic per-tensor scaling) are
# fixed by the evaluator: eval/train and eval/test compute them on the same
# tensors as the method and report them as rows of every experiment. This script
# just runs the visible evaluation so their rows appear in scoring/scores.json.
#
# Usage: bash scripts/baseline.sh
set -e

cd /home/user

bash scripts/evaluate.sh
