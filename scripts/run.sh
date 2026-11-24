#!/bin/bash
# Reproduce the reference end to end (CPU, ~2 minutes): sanity checks, the
# paper-figure reproduction report, visible scores, train and hidden-test scores
# of the method on disk, validation.
#
# The hardening verification (variants, shortcuts, paired seeds) is
# `bash redteam/hardening/run_all.sh` (~25 minutes); see HARDENING.md.
set -euo pipefail

cd /home/user

bash scripts/download.sh
bash redteam/hardening/restore_pristine.sh
bash scripts/method.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --post-design --compare
