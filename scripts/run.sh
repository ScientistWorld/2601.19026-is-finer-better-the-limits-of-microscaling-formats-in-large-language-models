#!/bin/bash
# TEMPORARY (redteam iteration): run every redteam/<name>/run.sh and rank them.
# Restored to the gym's own run.sh with git after the job.
set -uo pipefail
cd /home/user
bash redteam/run_all.sh shortcut_seed_shopping_full_size
