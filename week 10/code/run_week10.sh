#!/bin/sh
set -eu
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PROJECT_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)
export MPLBACKEND=Agg
export MPLCONFIGDIR="${TMPDIR:-/tmp}/week10-matplotlib"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/week10-cache"
mkdir -p "$MPLCONFIGDIR"
python3 "$SCRIPT_DIR/run_week10.py"
python3 "$SCRIPT_DIR/create_week10_training_fit.py"
python3 "$SCRIPT_DIR/create_week10_figures.py"
python3 "$SCRIPT_DIR/build_week10_reports.py"
echo "Week 10 outputs: $PROJECT_ROOT/week 10/visualizations"
