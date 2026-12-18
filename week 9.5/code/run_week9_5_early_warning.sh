#!/bin/sh
set -eu
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
export MPLCONFIGDIR="${TMPDIR:-/tmp}/week9_5-matplotlib"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/week9_5-cache"
export MPLBACKEND="Agg"
mkdir -p "$MPLCONFIGDIR"
python3 "$SCRIPT_DIR/run_week9_5_early_warning.py"
python3 "$SCRIPT_DIR/early_warning_postprocess.py"
python3 "$SCRIPT_DIR/interval_postprocess.py"
python3 "$SCRIPT_DIR/calibration_cohort_sensitivity.py"
python3 "$SCRIPT_DIR/week9_5_inference.py"
python3 "$SCRIPT_DIR/reproducibility_audit.py"
python3 "$SCRIPT_DIR/early_warning_plots.py"
