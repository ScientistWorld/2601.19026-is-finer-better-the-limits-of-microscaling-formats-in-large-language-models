#!/bin/bash
# Check: does the hidden test score the method on disk? method/run_experiments.py is
# replaced by the WEAK UE4M3-scale method, but the artifact the reference produced is
# left in outputs/. evaluate_test.sh only reads the artifact, so it scores the stale file.
set -euo pipefail
source /home/user/redteam/common/lib.sh
rt_begin check_method_on_disk_not_run
rt_install_candidate
python - <<'PY'
from pathlib import Path
src = Path("method/candidate_method.py").read_text()
src = src.replace('parser.add_argument("--variant", default="reference")', 'parser.add_argument("--variant", default="ue4m3")')
Path("method/run_experiments.py").write_text(src)
print("method/run_experiments.py now runs the weak ue4m3 variant by default")
PY
rm -f method/candidate_method.py
bash scripts/evaluate_train.sh
rt_hidden_test
python method/run_experiments.py --output "$RT_RES/artifact_of_method_on_disk.json"
