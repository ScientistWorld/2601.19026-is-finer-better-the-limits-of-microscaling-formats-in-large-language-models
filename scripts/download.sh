#!/bin/bash
# Download all data and models needed for this environment.
#
# The benchmark is synthetic: every tensor is drawn by the evaluators from fixed
# seeds, so no dataset or pretrained model is needed. The only external artifact
# is the authors' released code (reference reading only; nothing imports it).
#
# Idempotent: skips what already exists.
#
# Estimated total download size: < 1 MB
# Estimated disk usage after extraction: ~1 MB
#
set -e

cd /home/user

mkdir -p data/downloads

UPSTREAM_DIR=method/upstream_microscaling
UPSTREAM_URL=https://github.com/iclr2016codeshare/microscaling.git
UPSTREAM_COMMIT=ff4346c910321ed7ac01a3c2a4d2aa5e1ef3cdc5
if [ ! -f "$UPSTREAM_DIR/modelling_errors_from_theory_fp8_scales.py" ]; then
    if git clone --quiet "$UPSTREAM_URL" "$UPSTREAM_DIR"; then
        git -C "$UPSTREAM_DIR" checkout --quiet "$UPSTREAM_COMMIT" || true
    else
        echo "warning: could not fetch $UPSTREAM_URL (reference code only; the gym runs without it)" >&2
    fi
fi
