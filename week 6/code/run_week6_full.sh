#!/usr/bin/env bash
set -euo pipefail

# Full Week 6 regeneration script.
#
# What this does:
# 1) removes the current week 6/visualizations folder, unless WEEK6_KEEP_BACKUP=1
# 2) regenerates all Week 6 distance matrices, including metric-weight grids
# 3) compares every available metric, linkage, and threshold
# 4) generates every scenario folder, not just the top scenarios
# 5) generates sequential clustering outputs for both CNA and RN
# 6) profiles the final exploratory clusters for report-ready interpretation
# 7) writes timestamped logs to week 6/code/week6_run_logs

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$ROOT_DIR"

if [ -z "${PYTHON_BIN:-}" ] && [ -x "$ROOT_DIR/.venv/bin/python" ]; then
  PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

export MPLCONFIGDIR="${MPLCONFIGDIR:-$ROOT_DIR/.cache/matplotlib}"
mkdir -p "$MPLCONFIGDIR"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="$SCRIPT_DIR/week6_run_logs/$STAMP"
mkdir -p "$LOG_DIR"

echo "============================================================"
echo "Week 6 full regeneration"
echo "Project root: $ROOT_DIR"
echo "Python: $PYTHON_BIN"
echo "Matplotlib cache: $MPLCONFIGDIR"
echo "Run stamp: $STAMP"
echo "Logs: $LOG_DIR"
echo "============================================================"

if [ -d "$ROOT_DIR/week 6/visualizations" ] && [ "${WEEK6_KEEP_BACKUP:-0}" = "1" ]; then
  BACKUP_DIR="$ROOT_DIR/week 6/visualizations_backup_$STAMP"
  echo "Backing up existing week 6/visualizations to:"
  echo "$BACKUP_DIR"
  mv "$ROOT_DIR/week 6/visualizations" "$BACKUP_DIR"
elif [ -d "$ROOT_DIR/week 6/visualizations" ]; then
  echo "Removing existing week 6/visualizations so only newest outputs remain."
  rm -rf "$ROOT_DIR/week 6/visualizations"
fi

mkdir -p "$ROOT_DIR/week 6/visualizations"

echo
echo "[1/5] Syntax check"
"$PYTHON_BIN" -m py_compile \
  "week 6/code/week6_common.py" \
  "week 6/code/week6_1_compute_multimetric_matrices.py" \
  "week 6/code/week6_2_compare_metrics_and_linkage.py" \
  "week 6/code/week6_3_sequential_metric_clustering.py" \
  "week 6/code/week6_4_profile_final_clusters.py" \
  2>&1 | tee "$LOG_DIR/01_py_compile.log"

echo
echo "[2/5] Compute all metric matrices, including weight-grid combinations"
"$PYTHON_BIN" "week 6/code/week6_1_compute_multimetric_matrices.py" \
  2>&1 | tee "$LOG_DIR/02_compute_multimetric_matrices.log"

echo
echo "[3/5] Compare all metrics/linkages/thresholds and generate every scenario"
WEEK6_GENERATE_ALL_SCENARIOS=1 \
"$PYTHON_BIN" "week 6/code/week6_2_compare_metrics_and_linkage.py" \
  2>&1 | tee "$LOG_DIR/03_compare_metrics_and_linkage_all_scenarios.log"

echo
echo "[4/5] Generate sequential clustering outputs for CNA and RN"
WEEK6_SEQ_TARGET=all \
"$PYTHON_BIN" "week 6/code/week6_3_sequential_metric_clustering.py" \
  2>&1 | tee "$LOG_DIR/04_sequential_metric_clustering_all_targets.log"

echo
echo "[5/5] Profile final exploratory clusters"
"$PYTHON_BIN" "week 6/code/week6_4_profile_final_clusters.py" \
  2>&1 | tee "$LOG_DIR/05_profile_final_clusters.log"

echo
echo "============================================================"
echo "Week 6 full regeneration complete."
echo "New outputs: $ROOT_DIR/week 6/visualizations"
echo "Logs: $LOG_DIR"
echo "============================================================"

echo
echo "Key files to inspect:"
echo "- week 6/visualizations/matrices/metric_combinations.csv"
echo "- week 6/visualizations/comparison/threshold_search_summary.csv"
echo "- week 6/visualizations/comparison/best_configurations.csv"
echo "- week 6/visualizations/comparison/top_configurations.csv"
echo "- week 6/visualizations/comparison/best_configurations.png"
echo "- week 6/visualizations/sequential_cna_dtw_z_then_euclidean_raw/sequential_summary.csv"
echo "- week 6/visualizations/sequential_rn_dtw_z_then_euclidean_raw/sequential_summary.csv"
echo "- week 6/visualizations/final_cluster_profiles/final_cluster_profile_narrative.md"
