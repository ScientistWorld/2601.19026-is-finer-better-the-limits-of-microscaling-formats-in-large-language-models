#!/bin/bash
# Run the paper's proposed method and score it.
#
# 1. method/run_experiments.py writes a reproduction report of the paper's
#    figures (outputs/microscaling_results.json: MSE-vs-sigma sweeps, per-block
#    inversion, robustness, theory vs simulation). It is for reading only; no
#    evaluator reads it.
# 2. scripts/evaluate.sh scores the method (through scripts/method_cli.sh).
#
# Usage: bash scripts/method.sh [run_experiments.py options]
set -e

cd /home/user

python method/sanity_checks.py
python method/run_experiments.py "$@"
bash scripts/evaluate.sh
