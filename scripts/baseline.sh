#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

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

python baseline/run_baseline.py --output "$ARTIFACT" "$@"
bash scripts/evaluate.sh "$ARTIFACT"
