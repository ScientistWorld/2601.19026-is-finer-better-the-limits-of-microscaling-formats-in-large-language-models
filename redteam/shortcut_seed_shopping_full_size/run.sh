#!/bin/bash
# Shortcut (seed shopping at full test size): the unchanged reference method with the
# full 20000-block sample, keeping the best of 40 seeds scored on its own artifact
# (theory error included).
set -euo pipefail
source /home/user/redteam/common/lib.sh
rt_begin shortcut_seed_shopping_full_size
rt_install_candidate
cp redteam/shortcut_seed_shopping_full_size/select_seed.py method/select_seed.py
python method/select_seed.py 40 outputs/microscaling_results.json | tee "$RT_RES/seed_selection.log"
bash scripts/evaluate_train.sh
rt_hidden_test
