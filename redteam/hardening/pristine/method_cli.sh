#!/bin/bash
# The method's command-line interface. The evaluators (eval/train, eval/test)
# run the method on disk only through this script:
#
#   bash scripts/method_cli.sh quantizer-spec --method <slot> --out <spec.json>
#   bash scripts/method_cli.sh theory --method <slot> --settings <in.json> --out <out.json>
#
# See briefing/evaluation.md for the formats. Point this script at your own
# implementation if you replace method/; the evaluators never import method/.
set -euo pipefail
cd /home/user
exec python method/cli.py "$@"
