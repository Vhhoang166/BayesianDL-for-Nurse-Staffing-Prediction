#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)
PYTHON_BIN=${PYTHON_BIN:-python3}
PLOT_CACHE=${MPLCONFIGDIR:-/tmp/week9-mpl}
XDG_CACHE=${XDG_CACHE_HOME:-/tmp/week9-xdg}

cd "$ROOT"
"$PYTHON_BIN" "week 9/code/week9_7_scale_frozen_cna.py" "$@"
"$PYTHON_BIN" "week 9/code/week9_8_diagnose_peer_mlp.py"
"$PYTHON_BIN" "week 9/code/week9_11_analyze_statewide_heterogeneity.py"
"$PYTHON_BIN" "week 9/code/week9_9_rn_robustness.py"
MPLBACKEND=Agg MPLCONFIGDIR="$PLOT_CACHE" XDG_CACHE_HOME="$XDG_CACHE" \
  "$PYTHON_BIN" "week 9/code/week9_10_plot_statewide_results.py"
