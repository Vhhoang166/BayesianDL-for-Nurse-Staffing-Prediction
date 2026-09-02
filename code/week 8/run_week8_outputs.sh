#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$ROOT_DIR"
MPLCONFIGDIR="/private/tmp/mpl-week8" XDG_CACHE_HOME="/private/tmp/xdg-week8" \
  ./.venv/bin/python "code/week 8/week8_1_single_facility_prediction.py"

pandoc "reports and documents/week8_single_facility_prediction_report.md" \
  -s \
  --css "master_report.css" \
  --metadata title="Week 8 Single-Facility Prediction Pilot" \
  -o "reports and documents/week8_single_facility_prediction_report.html"

(
  cd "reports and documents"
  pandoc "week8_single_facility_prediction_report.md" \
    --resource-path "." \
    --metadata title="Week 8 Single-Facility Prediction Pilot" \
    -o "week8_single_facility_prediction_report.docx"
)

./.venv/bin/python "code/week 8/week8_2_style_report_docx.py"

(
  cd "reports and documents"
  zip -qr "week8_prediction_report_package.zip" \
    "week8_single_facility_prediction_report.html" \
    "week8_single_facility_prediction_report.md" \
    "week8_single_facility_prediction_report.docx" \
    "master_report.css" \
    "week8_figures"
)
