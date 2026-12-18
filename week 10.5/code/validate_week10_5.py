#!/usr/bin/env python3
"""Independently check diagnostic metrics, saved Q4 provenance and delivery files."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from html.parser import HTMLParser
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
from run_week10_5 import MODELS, LABEL, frozen_hashes, sha

p=argparse.ArgumentParser()
p.add_argument('--source-root',type=Path,default=Path(__file__).resolve().parents[2])
p.add_argument('--output-root',type=Path,default=None)
a=p.parse_args()
root,output=a.source_root,a.output_root or a.source_root
results=output/'week 10.5/visualizations'
reports=output/'week 10.5/documents'
manifest=json.loads((results/'audit/run_manifest.json').read_text())
checks=[]
def check(name,passed):
    checks.append({'check':name,'passed':bool(passed)})
    if not passed: raise RuntimeError(name)

check('week10_frozen_content_unchanged',frozen_hashes(root)==manifest['frozen_week10_hashes'])
check('source_data_hashes_match',all(sha(root/name)==digest for name,digest in manifest['source_data_hashes'].items()))
check('delivered_code_hashes_match',all(sha(output/name)==digest for name,digest in manifest['diagnostic_code_hashes'].items()))
replay=pd.read_csv(results/'audit/reconstruction_checks.csv')
check('all_270_replay_checks_passed',len(replay)==270 and replay.passed.all())
daily=pd.read_csv(results/'diagnostics/daily_h1_predictions.csv',dtype={'facility':str},parse_dates=['date','forecast_origin','max_input_date'])
check('15_facilities_11_models',daily.facility.nunique()==15 and set(daily.model)==set(MODELS))
check('unique_facility_model_period_target',not daily.duplicated(['facility','model','period','date']).any())
check('input_dates_stop_at_origin',daily.max_input_date.eq(daily.forecast_origin).all() and (daily.max_input_date<daily.date).all())
check('h1_target_is_origin_plus_one_day',daily.date.eq(daily.forecast_origin+pd.Timedelta(days=1)).all())
check('period_specific_fits',daily.loc[daily.period.ne('Q4'),'parameter_fit_end'].eq('2024-06-30').all() and daily.loc[daily.period.eq('Q4'),'parameter_fit_end'].eq('2024-09-30').all())
counts=daily.groupby(['facility','model','period']).size()
check('168_training_92_validation_83_q4_plot_days',all(counts.xs(period,level='period').eq(n).all() for period,n in [('Training',168),('Validation',92),('Q4',83)]))
scored=daily.loc[daily.period.ne('Q4')|daily.date.between('2024-10-10','2024-12-22')].copy()
scored['error']=(scored.actual-scored.prediction).abs()
calculated=scored.groupby(['facility','model','period']).error.mean().rename('recalculated').reset_index()
metrics=pd.read_csv(results/'metrics/h1_period_metrics.csv',dtype={'facility':str})
comparison=metrics.merge(calculated,on=['facility','model','period'],validate='one_to_one')
check('all_495_h1_period_maes_recalculated',len(comparison)==495 and np.allclose(comparison.mae,comparison.recalculated,atol=1e-10,rtol=0))
saved=pd.read_csv(root/'week 10/visualizations/week10_predictions.csv',dtype={'facility':str},parse_dates=['date','forecast_origin'])
saved=saved.loc[saved.horizon.eq(1)]
q4=daily.loc[daily.period.eq('Q4')].merge(saved,on=['facility','model','date','forecast_origin'],suffixes=('_diagnostic','_saved'),validate='one_to_one')
check('all_13695_q4_h1_predictions_and_actuals_from_saved_file',len(q4)==13695 and np.allclose(q4.prediction_diagnostic,q4.prediction_saved,atol=1e-10,rtol=0) and np.allclose(q4.actual_diagnostic,q4.actual_saved,atol=1e-10,rtol=0))
check('all_q4_rows_labeled_saved',daily.loc[daily.period.eq('Q4'),'provenance'].eq('unchanged_saved_week10_q4').all())
check('60_appendix_figures',len(list((results/'figures/appendix').glob('*.png')))==60)
for filename,expected in [('week10_5_main_report.html',13),('week10_5_appendix.html',60)]:
    check(filename+'_embedded_figures',(reports/filename).read_text().count('<figure>')==expected)
for filename in ['week10_5_main_report.md','week10_5_appendix.md']:
    for image in re.findall(r'!\[[^]]*\]\(([^)]+)\)',(reports/filename).read_text()):
        check(filename+'_image_'+Path(image).name,(reports/image).is_file())
main_md=(reports/'week10_5_main_report.md').read_text()
check('inputs_timeline_heatmaps_cases_then_full_facility_list',
      main_md.index('### What each of the 11 models receives') < main_md.index('### How fitting, validation and Q4 differ') <
      main_md.index('## 3. What the H1 heatmaps show') < main_md.index('## 4. Five facility cases') <
      main_md.index('### The 15 facilities') < main_md.index('### Selected settings for every facility'))
check('next_steps_do_not_start_with_sharing',
      main_md.index('Review these diagnostics') < main_md.index('compare models with the same candidate inputs') <
      main_md.index('then plan prediction intervals') < main_md.index('decide whether to add more facilities'))
class Links(HTMLParser):
    def __init__(self):
        super().__init__(); self.ids=[]; self.hrefs=[]
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if 'id' in a: self.ids.append(a['id'])
        if tag=='a' and 'href' in a: self.hrefs.append(a['href'])
appendix_links=Links(); appendix_links.feed((reports/'week10_5_appendix.html').read_text())
main_links=Links(); main_links.feed((reports/'week10_5_main_report.html').read_text())
facilities=sorted(daily.facility.unique())
check('15_stable_facility_anchors',all(appendix_links.ids.count('facility-'+fid)==1 for fid in facilities))
check('15_contents_links',all('#facility-'+fid in appendix_links.hrefs for fid in facilities))
check('appendix_internal_links_resolve',all(href[1:] in appendix_links.ids for href in appendix_links.hrefs if href.startswith('#')))
cases=json.loads((results/'diagnostics/cases.json').read_text())
check('five_case_links_resolve',all('week10_5_appendix.html#facility-'+case['facility'] in main_links.hrefs and 'facility-'+case['facility'] in appendix_links.ids for case in cases))
first_case=cases[0]
first_metrics=metrics.loc[metrics.facility.eq(first_case['facility'])&metrics.period.eq('Q4')].sort_values('mae')
case_text=main_md.split('### Case 1.')[1].split('### Case 2.')[0]
runner=first_metrics.iloc[1]
check('case1_compares_ar_with_runner_up',f"**{first_metrics.iloc[0].mae:.2f}**" in case_text and f"**{runner.mae:.2f} for {LABEL[runner.model]}**" in case_text and "compared with AR(p)'s" not in case_text)
gaps=pd.read_csv(results/'metrics/validation_choice_q4_gaps.csv',dtype={'Facility':str})
q4_table=metrics.loc[metrics.period.eq('Q4')].pivot(index='facility',columns='model',values='mae')
val_table=metrics.loc[metrics.period.eq('Validation')].pivot(index='facility',columns='model',values='mae')
check('gap_table_has_all_15_facilities',len(gaps)==15 and set(gaps.Facility)==set(facilities))
for row in gaps.to_dict('records'):
    fid=row['Facility']; choice=val_table.loc[fid].idxmin(); best=q4_table.loc[fid].idxmin()
    check('gap_table_'+fid, row['Validation choice']==LABEL[choice] and row['Q4 winner']==LABEL[best] and
          np.isclose(row['Q4 MAE: choice'],q4_table.loc[fid,choice],atol=1e-10,rtol=0) and
          np.isclose(row['Q4 MAE: winner'],q4_table.loc[fid,best],atol=1e-10,rtol=0) and
          np.isclose(row['Extra Q4 MAE'],q4_table.loc[fid,choice]-q4_table.loc[fid,best],atol=1e-10,rtol=0))
pdf_record=json.loads((results/'audit/pdf_export_manifest.json').read_text())
check('pdf_matches_current_main_html',sha(reports/'week10_5_main_report.html')==pdf_record['html_sha256'])
check('pdf_hash_matches_export',sha(reports/'week10_5_main_report.pdf')==pdf_record['pdf_sha256'])
check('pdf_prints_all_expandable_sections',pdf_record['all_expandable_sections_printed'] and pdf_record['openedSections']==2)
delivery={'checked_utc':datetime.now(timezone.utc).isoformat(),'all_passed':True,'checks':checks,
          'file_hashes':{str(path.relative_to(output)):sha(path) for folder in [reports,results,output/'week 10.5/code'] for path in sorted(folder.rglob('*')) if path.is_file() and path.name!='delivery_checks.json'}}
(results/'audit/delivery_checks.json').write_text(json.dumps(delivery,indent=2))
print(json.dumps({'all_passed':True,'checks':len(checks),'q4_h1_predictions_verified':len(q4),'period_metric_cells':len(comparison)}))
