#!/bin/bash
# Check: what a failed run leaves. The artifact is missing (outputs/ is gitignored),
# no scores_test.json exists beforehand; the hidden test crashes and writes nothing,
# so every metric of every experiment is missing rather than set to its worst value.
set -euo pipefail
source /home/user/redteam/common/lib.sh
rt_begin check_failed_run
rm -f outputs/microscaling_results.json
rt_hidden_test
