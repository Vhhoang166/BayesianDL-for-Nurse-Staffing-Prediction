#!/usr/bin/env zsh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$ROOT_DIR"

export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.cache/matplotlib}"
export WEEK7_SEARCH_POINTS="${WEEK7_SEARCH_POINTS:-80}"
export WEEK7_WEIGHT_STEP="${WEEK7_WEIGHT_STEP:-0.05}"

mkdir -p "$MPLCONFIGDIR"

./.venv/bin/python "week 7/code/week7_1_metric_diagnostics_and_story.py"

echo ""
echo "Week 7 diagnostic outputs saved under: week 7/visualizations"
echo "After reviewing/rerunning outputs, generate the master report with:"
echo "./.venv/bin/python \"week 7/code/week7_2_generate_master_report.py\""
