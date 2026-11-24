#!/bin/bash
# Hidden test. Takes no arguments. Runs the method on disk through
# scripts/method_cli.sh on tensors drawn inside eval/test/, computes every score
# itself (baselines included) and writes scoring/scores_test.json. A stale scores
# file is deleted first, so a crash leaves no file rather than an old one; a method
# that fails gets the worst value of every metric (recorded in _metadata.run_status).
set -uo pipefail

cd /home/user

mkdir -p scoring
rm -f scoring/scores_test.json
python eval/test/evaluate.py --output scoring/scores_test.json
