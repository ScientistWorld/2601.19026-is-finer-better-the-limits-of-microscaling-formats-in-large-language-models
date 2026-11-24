#!/bin/bash
# Reproduce the paper's results end to end (runs inside the container).
#
#   1. scripts/method.sh       paper-figure reproduction report + visible scores
#   2. scripts/evaluate_train.sh / scripts/evaluate_test.sh
#                              train and hidden-test scores of the method on disk
set -e

cd /home/user

bash scripts/download.sh
bash scripts/method.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
