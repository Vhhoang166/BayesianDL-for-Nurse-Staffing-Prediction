#!/usr/bin/env python3
"""Audit a reporting-only Week 11 revision without loading or fitting models."""
import argparse
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd
from week11_report_diagnostics import load_daily, period_metrics, FAMILIES, INPUTS

from layout_support import frozen_files_match, remap

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

class DocumentLinks(HTMLParser):
    def __init__(self):
        super().__init__();self.links=[];self.images=[];self.assets=[]
    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        if tag=='a' and 'href' in attrs: self.links.append(attrs['href'])
        if tag=='img' and attrs.get('src'): self.images.append(attrs['src'])
        if tag in ('script','link') and (attrs.get('src') or attrs.get('href')):
            self.assets.append(attrs.get('src') or attrs['href'])

def science_files(root):
    result=root/'week 11/visualizations'
    paths=[]
    for folder in ['models','selection','metrics','predictions']:
        paths.extend(p for p in (result/folder).rglob('*') if p.is_file())
    for p in (result/'diagnostics').glob('*'):
        if p.is_file() and p.name not in ['report_examples.json','report_diagnostics.json','h1_period_metrics.csv']:
            paths.append(p)
    paths.extend(result/'audit'/name for name in ['protocol.json','point_setup_frozen.json','compatibility_repair.json','q4_evaluation.json','validation_checks.json','validation_score_replay.csv','forecast_path_replay.csv'])
    paths.extend(root/'week 11/code'/name for name in ['week11_features.py','week11_models.py','run_week11.py','config/week11_config.json'])
    return {str(p.relative_to(root)):sha(p) for p in sorted(paths)}

def validate(root,baseline=None,require_pdf=False):
    results=root/'week 11/visualizations'; reports=root/'week 11/documents'
    checks=[]
    def check(name,condition):
        checks.append(dict(check=name,passed=bool(condition)))
        if not condition: raise AssertionError(name)
    original=json.loads((results/'audit/validation_checks.json').read_text())
    check('original_full_modelling_audit_passed',original['all_passed'] and all(r['passed'] for r in original['checks']))
    frozen=science_files(root)
    legacy_hashes={**original['output_hashes'],**original['code_hashes']}
    legacy_guard={key:value for key,value in legacy_hashes.items() if remap(root,key) in frozen}
    check('scientific_artifacts_still_match_original_full_audit',len(legacy_guard)>150 and frozen_files_match(root,legacy_guard))
    if baseline:
        expected=json.loads(baseline.read_text())
        check('all_original_scientific_files_byte_identical',frozen==expected)
    saved=pd.read_csv(results/'diagnostics/h1_period_metrics.csv',dtype={'facility':str})
    daily=load_daily(results)
    recomputed=period_metrics(daily)
    keys=['facility','family','information_set','period']
    a=saved.set_index(keys).sort_index();b=recomputed.set_index(keys).sort_index()
    check('360_unique_period_h1_error_cells',len(a)==360 and not a.index.duplicated().any() and a.index.equals(b.index))
    for col in ['mae','rmse','bias','actual_mean','predicted_mean','actual_std','n']:
        check('saved_prediction_replay_'+col,np.allclose(a[col],b[col],atol=1e-10,rtol=1e-12))
    check('period_dates_match_saved_predictions',a[['start','end']].equals(b[['start','end']]))
    for period,n,start,end in [('Training',168,'2024-01-15','2024-06-30'),('Validation',92,'2024-07-01','2024-09-30'),('Q4',88,'2024-10-03','2024-12-29')]:
        g=saved.loc[saved.period.eq(period)]
        check(period+'_dates_and_counts',len(g)==120 and g.n.eq(n).all() and g.start.eq(start).all() and g.end.eq(end).all())
    dev=daily.loc[daily.period.ne('Q4')]
    check('development_models_fit_only_jan_jun',dev.parameter_fit_end.eq('2024-06-30').all())
    check('development_input_dates_before_target',(pd.to_datetime(dev.max_input_date)<dev.date).all())
    selected=json.loads((results/'selection/selected_models.json').read_text())
    scores=pd.DataFrame([dict(facility=s['facility'],family=s['family'],information_set=s['information_set'],validation_mae=s['validation_mae']) for s in selected])
    val=saved.loc[saved.period.eq('Validation')].merge(scores,on=keys[:3],validate='one_to_one')
    check('all_120_q3_selection_scores_replay',len(val)==120 and np.allclose(val.mae,val.validation_mae,atol=1e-9))
    fm=pd.read_csv(results/'metrics/common_targets_facility.csv',dtype={'facility':str})
    matched=saved.loc[saved.period.eq('Q4')].merge(fm.loc[fm.horizon.eq(1)&fm.information_set.isin(INPUTS)],on=keys[:3],suffixes=('_new','_old'),validate='one_to_one')
    check('all_120_q4_h1_metrics_match_original',len(matched)==120 and np.allclose(matched.mae_new,matched.mae_old,atol=1e-10))
    dictionary=pd.read_csv(results/'diagnostics/candidate_feature_dictionary.csv').set_index('feature')
    expanded=[s for s in selected if s['information_set']=='Expanded']
    external=sum(any(dictionary.loc[f,'source']!='cna' for f in s['feature_names']) for s in expanded)
    check('90_candidates_and_24_of_60_external_selections',len(dictionary)==90 and len(expanded)==60 and external==24)
    diagnostic=json.loads((results/'diagnostics/report_diagnostics.json').read_text())
    check('three_heatmaps_share_full_absolute_error_range',diagnostic['heatmap_vmin']==0 and np.isclose(diagnostic['heatmap_vmax'],saved.mae.max()))
    check('two_requested_expanded_arx_mlp_cases',{s['facility'] for s in diagnostic['comparisons']}=={'105250','105631'})
    for fid,family,expected in [('105250','ARX',7.39),('105250','MLP',10.51),('105631','ARX',11.02),('105631','MLP',9.83)]:
        value=saved.loc[saved.facility.eq(fid)&saved.family.eq(family)&saved.information_set.eq('Expanded')&saved.period.eq('Q4'),'mae'].iloc[0]
        check(fid+'_'+family+'_requested_number',round(value,2)==expected)
    band=diagnostic['band']
    ip=pd.read_csv(results/'predictions/prediction_intervals.csv',dtype={'facility':str})
    g=ip.loc[ip.facility.eq(band['facility'])&ip.family.eq(band['family'])&ip.information_set.eq('Expanded')&ip.horizon.eq(1)&np.isclose(ip.level,.9)]
    check('interval_band_57_later_days',len(g)==57 and g.date.min()=='2024-11-03' and g.date.max()=='2024-12-29')
    check('interval_band_coverage_replays_saved_bounds',int(((g.actual>=g.lower)&(g.actual<=g.upper)).sum())==band['covered'] and np.isclose(g.covered.mean(),band['coverage']))
    check('interval_band_width_and_mis_unchanged',np.isclose(g.width.mean(),band['mean_width']) and np.isclose(g.interval_score.mean(),band['mis']))
    eligible=ip.loc[ip.information_set.eq('Expanded')&ip.family.isin(['RF','MLP'])&ip.horizon.eq(1)&np.isclose(ip.level,.9)]
    check('interval_example_selection_rule_disclosed_and_replayed',np.isclose(eligible.groupby(['facility','family']).covered.mean().min(),band['coverage']))
    cohort=pd.read_csv(results/'diagnostics/cohort.csv',dtype={'provider_id':str})
    main=(reports/'week11_main_report.md').read_text(); html=(reports/'week11_main_report.html').read_text()
    appendix=(reports/'week11_appendix.html').read_text()
    for fid in cohort.provider_id:
        check('appendix_navigation_'+fid,bool(re.search(r"id=['\"]facility-"+fid+r"['\"]",appendix)) and bool(re.search(r"href=['\"]#facility-"+fid+r"['\"]",appendix)))
    images=re.findall(r'!\[[^\]]*\]\(([^)]+)\)',main)
    check('all_main_figures_exist',all((reports/p).exists() for p in images))
    check('three_period_figures_and_band_in_main',all(name in main for name in ['05_h1_training_absolute_mae.png','05_h1_validation_absolute_mae.png','05_h1_q4_absolute_mae.png','07_facility_90_percent_interval.png']))
    check('five_case_error_tables_in_main',main.count('### Example ')==5 and main.count('| Training H1 MAE |')==5)
    main_links=DocumentLinks();main_links.feed(html)
    check('main_html_has_no_hyperlinks',not main_links.links)
    check('main_html_figures_are_embedded',len(main_links.images)==12 and all(src.startswith('data:image/') for src in main_links.images) and not main_links.assets)
    appendix_links=DocumentLinks();appendix_links.feed(appendix)
    check('appendix_links_stay_within_document',bool(appendix_links.links) and all(href.startswith('#') for href in appendix_links.links))
    check('appendix_figures_are_embedded',all(src.startswith('data:image/') for src in appendix_links.images) and not appendix_links.assets)
    file_links=[]
    for path in reports.glob('*.md'):
        for label,target in re.findall(r'(?<!!)\[([^\]]+)\]\(([^)]+)\)',path.read_text()):
            if not target.startswith(('#','https://','http://')): file_links.append((path.name,target))
    check('no_cross_file_links_in_any_report_markdown',not file_links)
    check('main_names_candidate_vs_selected_count','Only 24 of the 60' in main)
    check('main_has_no_file_opening_or_delivery_instructions',not any(phrase in main for phrase in ['Reading the PDF?','Sending this report:','week11_appendix.html','week11_code_walkthrough.md','week11_technical_report.md']))
    export=json.loads((results/'audit/pdf_export.json').read_text())
    check('pdf_and_html_current_hashes',export['html_sha256']==sha(reports/'week11_main_report.html') and export['pdf_sha256']==sha(reports/'week11_main_report.pdf'))
    check('exporter_uses_independent_document_policy','No cross-file links.' in export.get('policy','') and 'local_link_base' not in export)
    # Optional PDF inspection when the runtime provides pypdf. Use --require-pdf
    # for delivery; never silently represent a skipped check as passed.
    try:
        from pypdf import PdfReader
    except ImportError:
        if require_pdf: raise RuntimeError('Use a runtime with pandas and pypdf for --require-pdf')
        pdf_status='Not inspected in this runtime; rerun with --require-pdf before delivery.'
    else:
        reader=PdfReader(reports/'week11_main_report.pdf')
        actions=[a.get_object().get('/A') for page in reader.pages for a in page.get('/Annots',[])]
        uris=[str(a.get_object().get('/URI','')) for a in actions if a]
        check('pdf_contains_no_creator_filesystem_actions',all(not re.search(r'file:|/Users/|/private/tmp|\.html(?:#|$)|\.md(?:#|$)',u,re.I) for u in uris))
        check('main_pdf_has_no_link_actions',not any(actions))
        pdf_text='\n'.join(page.extract_text() or '' for page in reader.pages)
        check('pdf_contains_same_diagnostic_sections',all(s in pdf_text for s in ['What changes from training to Q4','105250','105631','39 of 57','Training H1 MAE']))
        check('pdf_no_embedded_creator_paths','/Users/' not in pdf_text and 'file:///' not in pdf_text)
        pdf_status=dict(pages=len(reader.pages),uri_actions=uris)
    report=dict(checked_utc=datetime.now(timezone.utc).isoformat(),all_passed=all(c['passed'] for c in checks),
                scope='Reporting-only revision; no model fit, selection, forecasting or interval recalibration.',
                original_full_model_checks=len(original['checks']),checks=checks,pdf=pdf_status,
                science_hashes=frozen,code_hashes={p.name:sha(p) for p in (root/'week 11/code').glob('*') if p.is_file()},
                report_hashes={p.name:sha(p) for p in reports.glob('*') if p.is_file()},
                diagnostic_hashes={str(p.relative_to(results)):sha(p) for p in [results/'diagnostics/h1_period_metrics.csv',results/'diagnostics/report_diagnostics.json']})
    (results/'audit/report_diagnostics_checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f"Passed {len(checks)} reporting checks. Original {len(original['checks'])}-check model audit preserved. PDF: {pdf_status}")

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    p.add_argument('--baseline',type=Path,help='Scientific-file hash snapshot from before editing')
    p.add_argument('--snapshot',type=Path,help='Save a scientific-file hash snapshot and exit')
    p.add_argument('--require-pdf',action='store_true',help='Require pypdf and inspect every PDF link action')
    ARGS=p.parse_args();ARGS.root=ARGS.root.resolve()
    if ARGS.snapshot:
        ARGS.snapshot.write_text(json.dumps(science_files(ARGS.root),indent=2)+'\n')
        print('Saved pre-revision scientific-file hashes.')
    else: validate(ARGS.root,ARGS.baseline,ARGS.require_pdf)
