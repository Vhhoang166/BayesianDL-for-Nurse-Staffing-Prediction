#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)
PYTHON_BIN=${PYTHON_BIN:-python3}

cd "$ROOT"
"$PYTHON_BIN" "week 9/code/week9_7_scale_frozen_cna.py" "$@"
