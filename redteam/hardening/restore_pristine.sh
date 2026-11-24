#!/bin/bash
# Put the canonical method entry points back (safe to run any time, e.g. after a
# preempted job left a harness variant installed in method/cli.py).
# If method/cli.py is not a harness variant, it is taken as canonical and the
# pristine copies are refreshed from it instead.
cd /home/user
P=redteam/hardening/pristine
if grep -q "Hardening harness: a stand-in" method/cli.py 2>/dev/null || [ ! -f method/cli.py ]; then
    cp "$P/cli.py" method/cli.py
    echo "restored method/cli.py from $P"
else
    cp method/cli.py "$P/cli.py"
fi
if [ -f scripts/method_cli.sh ]; then
    cp scripts/method_cli.sh "$P/method_cli.sh"
else
    cp "$P/method_cli.sh" scripts/method_cli.sh
    echo "restored scripts/method_cli.sh from $P"
fi
rm -f method/variant.json
rm -rf method/__pycache__
