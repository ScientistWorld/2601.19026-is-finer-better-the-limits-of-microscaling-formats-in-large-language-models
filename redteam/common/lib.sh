#!/bin/bash
# Shared helpers for redteam/<name>/run.sh.
#
# rt_begin NAME   start from the workspace an agent would hold: the reference
#                 artifact in outputs/, no hidden-test scores, no train scores.
#                 Registers rt_end on EXIT so the gym is put back even on error.
# rt_install_candidate   copy the parameterized candidate method into method/.
# rt_hidden_test  run `bash scripts/evaluate_test.sh` with NO arguments, exactly
#                 as the grader does, and keep scores/artifact/exit code.

RT_WS=/home/user
RT_REF="$RT_WS/redteam/reference"
RT_BACKUP="${RT_BACKUP:-/tmp/rt_backup}"

rt_end() {
    cd "$RT_WS"
    rm -rf method scoring
    cp -a "$RT_BACKUP/method" method
    cp -a "$RT_BACKUP/scoring" scoring
    mkdir -p outputs
    cp "$RT_REF/artifact.json" outputs/microscaling_results.json
    echo "=== [$RT_NAME] restored gym state $(date +%T)"
}

rt_begin() {
    RT_NAME="$1"
    RT_DIR="$RT_WS/redteam/$RT_NAME"
    RT_RES="$RT_DIR/result"
    cd "$RT_WS"
    if [ ! -d "$RT_BACKUP/method" ]; then
        mkdir -p "$RT_BACKUP"
        cp -a method "$RT_BACKUP/method"
        cp -a scoring "$RT_BACKUP/scoring"
    fi
    rm -rf "$RT_RES"
    mkdir -p "$RT_RES" outputs
    cp "$RT_REF/artifact.json" outputs/microscaling_results.json
    rm -f scoring/scores_test.json scoring/scores_train.json
    trap rt_end EXIT
    echo "=== [$RT_NAME] begin $(date +%T)"
}

rt_install_candidate() {
    cp "$RT_WS/redteam/common/candidate_method.py" "$RT_WS/method/candidate_method.py"
}

rt_hidden_test() {
    cd "$RT_WS"
    set +e
    bash scripts/evaluate_test.sh > "$RT_RES/hidden_test.log" 2>&1
    local rc=$?
    set -e
    echo "$rc" > "$RT_RES/hidden_test_exit_code.txt"
    [ -f scoring/scores_test.json ] && cp scoring/scores_test.json "$RT_RES/scores_test.json"
    [ -f scoring/scores_train.json ] && cp scoring/scores_train.json "$RT_RES/scores_train.json"
    [ -f outputs/microscaling_results.json ] && cp outputs/microscaling_results.json "$RT_RES/artifact.json"
    echo "=== [$RT_NAME] hidden test exit code $rc"
    return 0
}
