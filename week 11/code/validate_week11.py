#!/usr/bin/env python3
"""Independent delivery, date, numerical, selector and forecast-prefix audits."""
import argparse
from datetime import datetime,timezone
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import sys
sys.dont_write_bytecode=True
import joblib
import numpy as np
import pandas as pd
import sklearn
import scipy
import statsmodels
from week11_features import FEATURES,NAMES,SOURCES,digest,load_quarters,facility_array,matrix,vector
from week11_models import path
from run_week11 import verify_protocol,check_feature_causality

HERE=Path(__file__).resolve().parent

def validate(root,output,require_pdf=True):
    results=output/'week 11/visualizations'; reports=output/'week 11/documents'
    protocol=verify_protocol(root,results); config=protocol['config']
    checks=[]
    def check(name,passed):
        checks.append(dict(check=name,passed=bool(passed)))
        if not passed: raise AssertionError(name)
    check('older_weeks_source_data_cohort_method_hashes',True)
    frozen=json.loads((results/'audit/point_setup_frozen.json').read_text())
    check('point_lock_protocol_digest',frozen['protocol_hash']==digest(results/'audit/protocol.json'))
    check('all_120_fitted_models_unchanged',len(frozen['model_hashes'])==120 and all(digest(results/'models'/name)==h for name,h in frozen['model_hashes'].items()))
    selected=json.loads((results/'selection/selected_models.json').read_text())
    check('selected_settings_hash',frozen['selected_hash']==digest(results/'selection/selected_models.json'))
    check('120_facility_family_information_set_choices',len(selected)==120 and len(set((r['facility'],r['family'],r['information_set']) for r in selected))==120)
    repair_path=results/'audit/compatibility_repair.json'
    if repair_path.exists():
        repair=json.loads(repair_path.read_text())
        check('compatibility_repair_changed_no_models_or_choices',repair['original_point_freeze']['model_hashes']==frozen['model_hashes'] and repair['original_point_freeze']['selected_hash']==frozen['selected_hash'])
        check('repair_chain_hash',digest(repair_path)==frozen['compatibility_repair_hash']==protocol['compatibility_repair_hash'])
    else:
        check('fresh_run_has_no_unrecorded_repair','compatibility_repair_hash' not in protocol and 'compatibility_repair_hash' not in frozen)
    check_feature_causality(); check('feature_future_perturbation_test',True)
    check('90_unique_common_candidate_definitions',len(FEATURES)==90 and FEATURES.feature.nunique()==90)
    check('selected_features_from_shared_pool_and_canonical',all(set(r['feature_names'])<=set(NAMES) and [NAMES.index(n) for n in r['feature_names']]==sorted(NAMES.index(n) for n in r['feature_names']) for r in selected))
    check('cna_only_contains_no_external_source',all(all(n.startswith('cna_') for n in r['feature_names']) for r in selected if r['information_set']=='CNA-only'))
    check('selected_p_prefix_present',all(r['feature_names'][:r['p']]==[f'cna_lag{j}' for j in range(1,r['p']+1)] for r in selected))
    selections=pd.DataFrame(selected)
    nested=selections.pivot(index=['facility','family'],columns='information_set',values='validation_mae')
    check('expanded_validation_search_contains_cna_control',(nested.Expanded<=nested['CNA-only']+1e-10).all())
    dev=pd.concat([pd.read_csv(p,dtype={'facility':str},parse_dates=['date','max_input_date']) for p in sorted((results/'diagnostics').glob('*_development_predictions.csv'))])
    check('development_rows_31200',len(dev)==31200)
    check('development_inputs_before_targets',(dev.max_input_date<dev.date).all())
    check('development_fits_initial_period_only',dev.parameter_fit_end.eq('2024-06-30').all())
    validation=dev.loc[dev.period.eq('Validation')].copy(); validation['error']=(validation.actual-validation.prediction).abs()
    validation_scores=validation.groupby(['facility','family','information_set']).error.mean().reset_index(name='replayed_validation_mae')
    replay=selections.merge(validation_scores,on=['facility','family','information_set'],validate='one_to_one')
    check('all_120_saved_selection_scores_reproduce',len(replay)==120 and np.allclose(replay.validation_mae,replay.replayed_validation_mae,atol=1e-8,rtol=0))
    replay[['facility','family','information_set','validation_mae','replayed_validation_mae']].to_csv(results/'audit/validation_score_replay.csv',index=False)
    frame=pd.read_csv(results/'predictions/q4_daily_predictions.csv',dtype={'facility':str},parse_dates=['date','forecast_origin','max_actual_input_date'])
    check('44550_complete_q4_predictions',len(frame)==44550 and frame.facility.nunique()==15)
    check('unique_daily_paths',not frame.duplicated(['facility','family','information_set','forecast_origin','horizon']).any())
    check('actual_and_prediction_finite_nonnegative',np.isfinite(frame[['actual','prediction']]).all().all() and frame[['actual','prediction']].ge(0).all().all())
    check('origin_and_horizon_match_targets',(frame.date-frame.forecast_origin).dt.days.eq(frame.horizon).all())
    check('all_actual_inputs_at_origin_or_before',frame.max_actual_input_date.eq(frame.forecast_origin).all() and (frame.max_actual_input_date<frame.date).all())
    check('q4_fit_date_frozen',frame.loc[frame.information_set.ne('Baseline'),'parameter_fit_end'].eq('2024-09-30').all())
    evaluation=json.loads((results/'audit/q4_evaluation.json').read_text())
    check('q4_prediction_and_freeze_hashes',evaluation['prediction_hash']==digest(results/'predictions/q4_daily_predictions.csv') and evaluation['frozen_setup_hash']==digest(results/'audit/point_setup_frozen.json'))
    common=frame.loc[frame.date.between(config['common_target_start'],config['common_target_end'])].copy()
    check('43560_common_date_rows',len(common)==43560)
    check('same_88_target_dates_for_every_model_and_horizon',common.groupby(['facility','family','information_set','horizon']).date.nunique().eq(88).all())
    common['absolute_error']=(common.actual-common.prediction).abs()
    common['ape']=np.where(common.actual>config['mape_actual_threshold'],100*common.absolute_error/common.actual,np.nan)
    recalc=common.groupby(['facility','family','information_set','horizon']).agg(mae=('absolute_error','mean'),mape=('ape','mean'),mape_n=('ape','count')).reset_index()
    saved=pd.read_csv(results/'metrics/common_targets_facility.csv',dtype={'facility':str})
    merged=saved.merge(recalc,on=['facility','family','information_set','horizon'],suffixes=('_saved','_audit'),validate='one_to_one')
    check('all_495_facility_horizon_maes_recalculate',len(merged)==495 and np.allclose(merged.mae_saved,merged.mae_audit,atol=1e-9,rtol=0))
    check('guarded_mape_and_denominators_recalculate',np.allclose(merged.mape_saved,merged.mape_audit,atol=1e-9,rtol=0,equal_nan=True) and merged.mape_n_saved.eq(merged.mape_n_audit).all())
    for name,keys in [('horizon',['family','information_set','horizon']),('overall',['family','information_set'])]:
        recomputed=common.groupby(keys).agg(mae=('absolute_error','mean'),mape=('ape','mean')).reset_index()
        recorded=pd.read_csv(results/'metrics'/f'common_targets_{name}.csv')
        comparison=recorded.merge(recomputed,on=keys,suffixes=('_saved','_audit'),validate='one_to_one')
        check(name+'_headline_point_metrics_recalculate',np.allclose(comparison.mae_saved,comparison.mae_audit,atol=1e-9,rtol=0) and np.allclose(comparison.mape_saved,comparison.mape_audit,atol=1e-9,rtol=0,equal_nan=True))
    check('mape_exclusions_do_not_change_mae_sample',saved.n.eq(88).all() and (saved.mape_n+saved.mape_excluded).eq(saved.n).all())
    paired=pd.read_csv(results/'metrics/paired_information_gain.csv',dtype={'facility':str})
    check('180_paired_information_gains',len(paired)==180 and np.allclose(paired.improvement_cna_minus_expanded,paired['CNA-only']-paired.Expanded,atol=1e-10,rtol=0))
    # A transparent synthetic probe checks own-prediction recursion and side-history persistence.
    class Probe:
        family='RF'
        def __init__(self): self.inputs=[]
        def predict(self,x): self.inputs.append(x.copy()); return x[:,0]+1
    probe_history=np.arange(40*len(SOURCES),dtype=float).reshape(40,len(SOURCES))+1
    probe_model=Probe(); probe=path(probe_model,probe_history,3)
    check('synthetic_own_cna_recursion',np.array_equal(probe,probe_history[-1,0]+np.arange(1,4)))
    check('synthetic_side_histories_persist_at_origin',all(
        all(x[0,NAMES.index(prefix+'_lag1')]==probe_history[-1,j] for j,(prefix,*_) in enumerate(SOURCES) if j>0)
        for x in probe_model.inputs))
    expected_mean=float(np.mean(np.r_[probe_history[-6:,0],probe[0]]))
    check('rolling_summaries_update_from_own_forecasts',np.isclose(probe_model.inputs[1][0,NAMES.index('cna_mean7')],expected_mean))
    data=load_quarters(root,[1,2,3,4],set(frame.facility))
    replay_rows=[]; selected_by_id={r['model_id']:r for r in selected}
    for fid in sorted(frame.facility.unique()):
        values,_=facility_array(data,fid,'2024-12-31')
        for record in (r for r in selected if r['facility']==fid):
            for origin in ['2024-09-30','2024-12-28']:
                model=joblib.load(results/'models'/f"{record['model_id']}.joblib")
                length=(pd.Timestamp(origin)-pd.Timestamp('2024-01-01')).days+1
                history=values[:length]
                if record['family']=='SARIMAX' and length>274:
                    x,y=matrix(history)
                    model.estimator=model.estimator.extend((y[260:]-model.y_mean)/model.y_std,exog=model.prep.transform(x[260:]),validate_specification=False)
                actual_path=path(model,history,3)
                expected=frame.loc[frame.model_id.eq(record['model_id'])&frame.forecast_origin.eq(origin)].sort_values('horizon').prediction.to_numpy()
                ok=np.allclose(actual_path,expected,atol=1e-7,rtol=1e-8)
                replay_rows.append(dict(model_id=record['model_id'],origin=origin,maximum_error=float(np.max(np.abs(actual_path-expected))),passed=bool(ok)))
            if record['family']=='SARIMAX':
                model=joblib.load(results/'models'/f"{record['model_id']}.joblib")
                x,y=matrix(values[:281]); xv,yv=x[260:],y[260:]
                first=model.validation(xv,yv)[0]; perturbed=yv.copy(); perturbed[0]+=1000
                check('same_target_not_used_'+record['model_id'],np.isclose(first,model.validation(xv,perturbed)[0],atol=1e-8,rtol=0))
        print(f'Validated first/last-origin paths: {fid}',flush=True)
    replay_paths=pd.DataFrame(replay_rows)
    check('240_paths_720_point_predictions_replayed',len(replay_paths)==240 and replay_paths.passed.all())
    replay_paths.to_csv(results/'audit/forecast_path_replay.csv',index=False)
    pi=pd.read_csv(results/'predictions/prediction_intervals.csv',dtype={'facility':str},parse_dates=['date','forecast_origin','maximum_calibration_target'])
    check('61560_interval_rows',len(pi)==61560)
    check('calibration_known_at_every_origin',(pi.maximum_calibration_target<=pi.forecast_origin).all())
    check('interval_assessment_only_later_common_dates',pi.date.between('2024-11-03','2024-12-29').all())
    check('interval_order_and_nonnegative_lower',pi.lower.ge(0).all() and (pi.lower<=pi.prediction).all() and (pi.prediction<=pi.upper).all())
    check('coverage_width_arithmetic',pi.covered.eq((pi.lower<=pi.actual)&(pi.actual<=pi.upper)).all() and np.allclose(pi.width,pi.upper-pi.lower,atol=1e-9))
    score=pi.upper-pi.lower+2/(1-pi.level)*np.maximum(pi.lower-pi.actual,0)+2/(1-pi.level)*np.maximum(pi.actual-pi.upper,0)
    check('all_interval_scores_recalculate',np.allclose(score,pi.interval_score,atol=1e-8,rtol=1e-10))
    for name,keys in [('facility',['facility','family','information_set','horizon','level']),('horizon',['family','information_set','horizon','level']),('overall',['family','information_set','level'])]:
        recomputed=pi.groupby(keys,as_index=False).agg(coverage=('covered','mean'),mean_width=('width','mean'),mis=('interval_score','mean'))
        recorded=pd.read_csv(results/'metrics'/f'interval_{name}.csv',dtype={'facility':str})
        comparison=recorded.merge(recomputed,on=keys,suffixes=('_saved','_audit'),validate='one_to_one')
        check(name+'_interval_metrics_recalculate',all(np.allclose(comparison[metric+'_saved'],comparison[metric+'_audit'],atol=1e-8,rtol=1e-10) for metric in ['coverage','mean_width','mis']))
    quantiles=pd.read_csv(results/'diagnostics/interval_calibration_quantiles.csv',dtype={'facility':str})
    check('1080_quantiles_with_29_october_residuals',len(quantiles)==1080 and quantiles.n_calibration.eq(29).all())
    for row in quantiles.itertuples():
        cal=frame.loc[frame.facility.eq(row.facility)&frame.family.eq(row.family)&frame.information_set.eq(row.information_set)&frame.horizon.eq(row.horizon)&frame.date.between('2024-10-03','2024-10-31')]
        sorted_errors=np.sort(np.abs(cal.actual-cal.prediction)); rank=int(np.ceil((len(cal)+1)*row.level))
        if rank!=row.order_statistic_rank or not np.isclose(sorted_errors[rank-1],row.absolute_residual_quantile,atol=1e-9): raise AssertionError('Calibration order statistic')
    check('all_finite_sample_order_statistics_recalculate',True)
    class Links(HTMLParser):
        def __init__(self): super().__init__(); self.ids=[]; self.hrefs=[]
        def handle_starttag(self,tag,attrs):
            a=dict(attrs)
            if 'id' in a: self.ids.append(a['id'])
            if tag=='a' and 'href' in a: self.hrefs.append(a['href'])
    app=Links(); app.feed((reports/'week11_appendix.html').read_text())
    check('15_appendix_id_links',all(app.ids.count('facility-'+fid)==1 and '#facility-'+fid in app.hrefs for fid in sorted(frame.facility.unique())))
    check('30_appendix_facility_plots',len(list((results/'figures/appendix').glob('*.png')))==30)
    for name in ['week11_main_report.md','week11_appendix.md']:
        for image in re.findall(r'!\[[^]]*\]\(([^)]+)\)',(reports/name).read_text()): check(name+'_image_'+Path(image).name,(reports/image).is_file())
    if require_pdf:
        pdf=json.loads((results/'audit/pdf_export.json').read_text())
        check('main_pdf_matches_current_html',pdf['html_sha256']==digest(reports/'week11_main_report.html') and pdf['pdf_sha256']==digest(reports/'week11_main_report.pdf'))
    check('final_historical_and_method_hashes_still_match',verify_protocol(root,results)==protocol)
    record=dict(checked_utc=datetime.now(timezone.utc).isoformat(),all_passed=True,checks=checks,
                versions={'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'statsmodels':statsmodels.__version__},
                code_hashes={str(p.relative_to(output)):digest(p) for p in sorted((output/'week 11/code').rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name!='.DS_Store'},
                output_hashes={str(p.relative_to(output)):digest(p) for folder in [results,reports] for p in sorted(folder.rglob('*')) if p.is_file() and p.name not in ['validation_checks.json','.DS_Store']})
    (results/'audit/validation_checks.json').write_text(json.dumps(record,indent=2))
    print(json.dumps({'passed':True,'checks':len(checks),'q4_predictions':len(frame),'common_target_predictions':len(common),'interval_rows':len(pi),'forecast_paths_replayed':len(replay_paths)}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--source-root',type=Path,default=HERE.parents[1]); p.add_argument('--output-root',type=Path); p.add_argument('--skip-pdf',action='store_true')
    a=p.parse_args(); validate(a.source_root,a.output_root or a.source_root,not a.skip_pdf)
