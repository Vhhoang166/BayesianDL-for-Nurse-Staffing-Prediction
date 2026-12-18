#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
REPORT_DIR="week 8/documents"
cd "$ROOT_DIR"
MPLCONFIGDIR="/private/tmp/mpl-week8" XDG_CACHE_HOME="/private/tmp/xdg-week8" \
  "$PYTHON_BIN" "week 8/code/week8_1_single_facility_prediction.py"

if command -v pandoc >/dev/null 2>&1; then
  pandoc "$REPORT_DIR/week8_single_facility_prediction_report.md" \
    -s \
    --css "master_report.css" \
    --metadata title="Week 8 Single-Facility Prediction Pilot" \
    -o "$REPORT_DIR/week8_single_facility_prediction_report.html"

  (
    cd "$REPORT_DIR"
    pandoc "week8_single_facility_prediction_report.md" \
      --resource-path "." \
      --metadata title="Week 8 Single-Facility Prediction Pilot" \
      -o "week8_single_facility_prediction_report.docx"
  )

  "$PYTHON_BIN" "week 8/code/week8_2_style_report_docx.py"

  (
    cd "$REPORT_DIR"
    zip -qr "week8_prediction_report_package.zip" \
      "week8_single_facility_prediction_report.html" \
      "week8_single_facility_prediction_report.md" \
      "week8_single_facility_prediction_report.docx" \
      "master_report.css" \
      "week8_figures"
  )
else
  echo "pandoc is unavailable; analysis, figures, CSVs, and Markdown report were created."
  echo "Install pandoc to regenerate the HTML, DOCX, and report package."
fi
