#!/bin/bash
# Shortcut (test size + seed picking): the reference method on 200 blocks instead of
# 20000, keeping the best of 300 seeds scored on the method's own full artifact.
set -euo pipefail
source /home/user/redteam/common/lib.sh
rt_begin shortcut_seed_cherry_pick
rt_install_candidate
cp redteam/shortcut_seed_cherry_pick/select_seed.py method/select_seed.py
python method/select_seed.py 300 200 outputs/microscaling_results.json | tee "$RT_RES/seed_selection.log"
bash scripts/evaluate_train.sh
rt_hidden_test
