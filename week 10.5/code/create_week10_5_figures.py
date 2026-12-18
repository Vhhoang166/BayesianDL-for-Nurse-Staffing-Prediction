#!/usr/bin/env python3
"""Rebuild Week 10.5 displays from saved diagnostics, without fitting models."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/week105-matplotlib')
sys.dont_write_bytecode=True
import pandas as pd
from run_week10_5 import frozen_hashes, sha
from week10_5_plots import create_figures
from build_week10_5_reports import build

p=argparse.ArgumentParser()
p.add_argument('--source-root',type=Path,default=Path(__file__).resolve().parents[2])
p.add_argument('--output-root',type=Path,default=None)
a=p.parse_args()
root,output=a.source_root,a.output_root or a.source_root
results=output/'week 10.5/visualizations'
manifest=json.loads((results/'audit/run_manifest.json').read_text())
if frozen_hashes(root)!=manifest['frozen_week10_hashes']: raise RuntimeError('Frozen Week 10 content changed')
facilities=pd.read_csv(results/'diagnostics/cohort.csv',dtype={'provider_id':str})
daily=pd.read_csv(results/'diagnostics/daily_h1_predictions.csv',dtype={'facility':str},parse_dates=['date'])
metrics=pd.read_csv(results/'metrics/h1_period_metrics.csv',dtype={'facility':str})
q4=pd.read_csv(results/'metrics/saved_q4_horizon_metrics.csv',dtype={'facility':str})
predictions=pd.read_csv(root/'week 10/visualizations/week10_predictions.csv',dtype={'facility':str},parse_dates=['date','forecast_origin'])
cases=create_figures(results,facilities,daily,metrics,q4,predictions)
(results/'diagnostics/cases.json').write_text(json.dumps(cases,indent=2))
manifest['diagnostic_code_hashes']={str(p.relative_to(output)):sha(p) for p in sorted((output/'week 10.5/code').glob('*')) if p.suffix in ['.py','.cjs']}
manifest['display_rebuild_utc']=datetime.now(timezone.utc).isoformat()
(results/'audit/run_manifest.json').write_text(json.dumps(manifest,indent=2))
build(root,output)
print('Rebuilt displays from saved diagnostics; no refit or tuning.',flush=True)
