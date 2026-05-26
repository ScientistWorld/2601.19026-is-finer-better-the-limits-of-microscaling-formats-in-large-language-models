#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

ARTIFACT="outputs/microscaling_results.json"
ARGS=("$@")
for ((i = 0; i < ${#ARGS[@]}; i++)); do
    case "${ARGS[$i]}" in
        --output)
            if (( i + 1 >= ${#ARGS[@]} )); then
                echo "error: --output requires a path" >&2
                exit 2
            fi
            ARTIFACT="${ARGS[$((i + 1))]}"
            ;;
        --output=*)
            ARTIFACT="${ARGS[$i]#--output=}"
            ;;
    esac
done

python method/run_experiments.py "$@"
bash scripts/evaluate.sh "$ARTIFACT"
