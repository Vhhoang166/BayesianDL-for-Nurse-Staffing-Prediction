#!/usr/bin/env python3
"""Independent checks of the saved peer-sharing experiment and report artifacts."""
import os,sys
sys.dont_write_bytecode=True
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(name,'1')
import argparse,hashlib,json,re,subprocess
from importlib.metadata import version
from pathlib import Path
from datetime import datetime,timezone
from html.parser import HTMLParser
import joblib,numpy as np,pandas as pd
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
from week12_core import *
from run_week12 import verify,sources,prior_hashes
from layout_support import frozen_files_match

class Assets(HTMLParser):
    def __init__(self):super().__init__();self.links=[];self.images=[];self.external=[]
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if tag=='a' and a.get('href') is not None:self.links.append(a['href'])
        if tag=='img' and a.get('src'):self.images.append(a['src'])
        if tag in ['script','link'] and (a.get('src') or a.get('href')):self.external.append(a.get('src') or a['href'])
def scalar_dtw(a,b,window):
    n=len(a);v=np.full((n+1,n+1),np.inf);v[0,0]=0
    for i in range(1,n+1):
        for j in range(max(1,i-window),min(n,i+window)+1):v[i,j]=abs(a[i-1]-b[j-1])+min(v[i-1,j],v[i,j-1],v[i-1,j-1])
    return v[n,n]
def validate(source,output,pdf_python):
    out=output/'week 12/visualizations';reports=output/'week 12/documents';checks=[]
    def check(name,value):
        checks.append(dict(check=name,passed=bool(value)))
        if not value:raise AssertionError(name)
    protocol=verify(source,out);cfg=protocol['config'];lock=json.loads((out/'audit/point_setup_frozen.json').read_text())
    check('protocol_method_data_and_previous_week_hashes',True)
    check('selection_matches_frozen_hash',digest(out/'selection/selected.json')==lock['selected_sha256'])
    check('all_30_fitted_models_unchanged',len(lock['model_hashes'])==30 and all(digest(out/'models'/p)==h for p,h in lock['model_hashes'].items()))
    cohort=pd.read_csv(out/'diagnostics/cohort.csv',dtype={'provider_id':str});oldcohort=pd.read_csv(source/cfg['cohort'],dtype={'provider_id':str})
    check('same_15_targets_and_size_order',len(cohort)==15 and cohort.equals(oldcohort))
    prep=json.loads((out/'audit/prepare_complete.json').read_text())
    check('clustering_outputs_unchanged_since_prepare',prep['cluster_sha256']==digest(out/'clustering/assignments.csv') and prep['matrix_sha256']==digest(out/'clustering/composite.npy'))
    assignments=pd.read_csv(out/'clustering/assignments.csv',dtype={'facility':str});ids=assignments.facility.tolist();index={fid:i for i,fid in enumerate(ids)}
    data=pd.read_csv(out/'diagnostics/development_cna.csv',index_col=0,parse_dates=True)
    raw_development=load(source,[1,2,3]).pivot(index='date',columns='PROVNUM',values='y').reindex(pd.date_range('2024-01-01','2024-09-30'))
    check('development_snapshot_matches_q1_q3_raw_data',data.shape==raw_development.shape and np.allclose(data.to_numpy(),raw_development[data.columns].to_numpy(),equal_nan=True))
    train=raw_development.iloc[:182]
    train_ok=train.notna().all()&(train>=0).all()&(train.eq(0).mean()<=.01)&(train.std(ddof=0)>1e-8)
    check('cluster_eligibility_uses_jan_jun_only',ids==sorted(train_ok.index[train_ok]))
    eligible=raw_development.notna().all()&(raw_development>=0).all()&(raw_development.eq(0).mean()<=.01)
    check('peer_eligibility_uses_jan_sep_only',assignments.eligible_peer.tolist()==[bool(eligible[fid]) for fid in ids])
    distances=np.load(out/'clustering/composite.npy');dtw=np.load(out/'clustering/dtw.npy')
    check('distance_finite_symmetric_zero_diagonal',np.isfinite(distances).all() and np.allclose(distances,distances.T) and np.allclose(np.diag(distances),0))
    raw=train[ids].to_numpy().T;z=(raw-raw.mean(axis=1,keepdims=True))/raw.std(axis=1,keepdims=True)
    corr=np.clip(1-np.corrcoef(z),0,2);np.fill_diagonal(corr,0)
    levels=np.abs(raw.mean(axis=1)[:,None]-raw.mean(axis=1)[None,:])
    check('correlation_component_replay',np.allclose(corr,np.load(out/'clustering/correlation.npy')))
    check('level_component_replay',np.allclose(levels,np.load(out/'clustering/level.npy')))
    check('composite_replays_earlier_fixed_weights',np.allclose(distances,.25*normalize(dtw)+.1*normalize(corr)+.65*normalize(levels)))
    for i,j in [(0,1),(2,80),(100,120),(250,400),(600,650)]:check(f'dtw_scalar_reference_{i}_{j}',np.isclose(dtw[i,j],scalar_dtw(z[i],z[j],14)))
    labels=fcluster(linkage(squareform(distances,checks=False),method='complete'),25,criterion='maxclust')
    check('25_cluster_memberships_replay',np.array_equal(labels,assignments.cluster) and len(set(labels))==25)
    selected=json.loads((out/'selection/selected.json').read_text());candidates=json.loads((out/'selection/candidates.json').read_text())
    membership=pd.read_csv(out/'clustering/target_membership.csv',dtype={'target':str});all_peers=pd.read_csv(out/'clustering/eligible_peer_memberships.csv',dtype={'target':str,'peer':str})
    check('15_selections_60_sharing_candidates',len(selected)==15 and len(candidates)==60)
    dev=pd.read_csv(out/'diagnostics/development_predictions.csv',dtype={'target':str},parse_dates=['date'])
    check('development_predictions_11700_rows',len(dev)==15*3*(168+92) and not dev.duplicated(['target','method','date']).any())
    check('development_fit_end_june_30',dev.parameter_fit_end.eq('2024-06-30').all())
    check('development_inputs_strictly_before_target',(pd.to_datetime(dev.max_input_date)<dev.date).all())
    local_settings=json.loads((source/cfg['baseline_selections']).read_text())
    candidate_replay=[]
    for r in selected:
        fid=r['target'];y=data[fid].to_numpy();base=next(a for a in local_settings if a['facility']==fid and a['family']=='ARX' and a['information_set']=='CNA-only')
        check(fid+'_same_target_columns_and_alpha',r['target_features']==base['feature_names'] and r['alpha']==base['setting']['alpha'])
        pool=[p for p in ids if p!=fid and labels[index[p]]==labels[index[fid]] and eligible[p]];pool.sort(key=lambda p:(distances[index[fid],index[p]],p))
        check(fid+'_same_cluster_nearest_eligible_peers',r['peer_ids']==pool[:r['peer_count']] and int(membership.set_index('target').loc[fid,'eligible_peers'])==len(pool))
        own=[a for a in candidates if a['target']==fid]
        best=min(own,key=lambda a:a['validation_mae'])
        check(fid+'_q3_only_candidate_selection',r['validation_mae']==best['validation_mae'] and r['recipe']==best['recipe'] and r['peer_ids']==best['peer_ids'])
        check(fid+'_validation_gate_rule',r['validation_gate_uses_sharing']==(r['validation_mae']<r['local_validation_mae']-1e-12))
        for c in own:
            x=design(y,[data[p].to_numpy() for p in c['peer_ids']],c['target_columns'],c['recipe'])
            m=fit(x[:168],y[14:182],c['alpha']);pred=predict(m,x[168:]);score=float(np.abs(pred-y[182:]).mean())
            candidate_replay.append(abs(score-c['validation_mae']))
        for method,peer_ids,recipe in [('Local',[],'lag1'),('Sharing',r['peer_ids'],r['recipe'])]:
            x=design(y,[data[p].to_numpy() for p in peer_ids],r['target_columns'],recipe);initial=fit(x[:168],y[14:182],r['alpha'])
            actual_dev=dev.loc[dev.target.eq(fid)&dev.method.eq(method)].sort_values('date')
            replay=np.r_[predict(initial,x[:168]),predict(initial,x[168:])]
            check(fid+'_'+method+'_training_validation_replay',np.allclose(replay,actual_dev.prediction,atol=1e-9))
    check('all_60_candidate_scores_replayed',max(candidate_replay)<1e-9)
    timing=json.loads((out/'audit/q4_evaluation.json').read_text())
    check('freeze_precedes_new_q4_completion',protocol['created_utc']<lock['frozen_utc']<timing['completed_utc'] and lock['q4_loaded_for_new_experiment'] is False)
    frame=pd.read_csv(out/'predictions/daily_predictions.csv',dtype={'target':str},parse_dates=['date','origin'])
    check('12150_unique_three_method_q4_predictions',len(frame)==15*3*90*3 and not frame.duplicated(['target','method','origin','horizon']).any())
    check('origin_horizon_target_dates_match',(frame.date==frame.origin+pd.to_timedelta(frame.horizon,unit='D')).all())
    check('all_actual_inputs_at_or_before_origin',(pd.to_datetime(frame.max_actual_input_date)<=frame.origin).all())
    check('q4_parameters_refit_only_jan_sep',frame.parameter_fit_end.eq('2024-09-30').all())
    check('predictions_finite_nonnegative',np.isfinite(frame[['actual','prediction']]).all().all() and (frame.prediction>=0).all())
    common=frame.loc[frame.date.between(*cfg['common_targets'])]
    for group,keys in [('facility',['target','size_group','method','horizon']),('horizon',['method','horizon']),('overall',['method'])]:
        replay=metrics(common,keys).set_index(keys).sort_index();saved=pd.read_csv(out/'metrics'/f'point_{group}.csv',dtype={'target':str}).set_index(keys).sort_index()
        check('point_'+group+'_mae_rmse_mape_bias_replay',replay.index.equals(saved.index) and all(np.allclose(replay[c],saved[c],atol=1e-10) for c in ['n','mae','rmse','mape','mape_n','mape_excluded','bias']))
    check('88_matched_target_days_per_target_method_horizon',common.groupby(['target','method','horizon']).size().eq(88).all())
    raw_actuals=load(source,[1,2,3,4])[['PROVNUM','date','y']].rename(columns={'PROVNUM':'target','y':'raw_actual'})
    actual_check=frame.merge(raw_actuals,on=['target','date'],validate='many_to_one')
    check('every_target_actual_matches_raw_pbj_date',len(actual_check)==len(frame) and np.allclose(actual_check.actual,actual_check.raw_actual,atol=1e-12))
    prior_points=pd.read_csv(source/'week 11/visualizations/predictions/q4_daily_predictions.csv',dtype={'facility':str},parse_dates=['date','forecast_origin'])
    prior_local=prior_points.loc[prior_points.family.eq('ARX')&prior_points.information_set.eq('CNA-only')].rename(columns={'facility':'target','forecast_origin':'origin'})
    local_comparison=frame.loc[frame.method.eq('Local')].merge(prior_local,on=['target','origin','date','horizon'],suffixes=('_new','_old'),validate='one_to_one')
    check('all_4050_local_q4_predictions_match_previous_arx',len(local_comparison)==4050 and np.allclose(local_comparison.prediction_new,local_comparison.prediction_old,atol=1e-8))
    gain=common.groupby(['target','horizon','method']).apply(lambda g:float(np.mean(np.abs(g.actual-g.prediction))),include_groups=False).unstack()
    saved_gain=pd.read_csv(out/'metrics/paired_gains.csv',dtype={'target':str}).set_index(['target','horizon']).sort_index()
    check('paired_gain_sign_and_magnitude',np.allclose((gain.Local-gain.Sharing).sort_index(),saved_gain.gain))
    for name in ['local_development_replay.csv','local_q4_replay.csv']:
        a=pd.read_csv(out/'audit'/name);check('prior_baseline_'+name,len(a)==15 and a.maximum_prediction_difference.max()<1e-8)
    # Independently replay saved paths from the raw observed prefixes.
    q4raw=load(source,[1,2,3,4]).pivot(index='date',columns='PROVNUM',values='y').reindex(pd.date_range('2024-01-01','2024-12-31')).ffill()
    traces=json.loads((out/'audit/path_traces.json').read_text());path_errors=[]
    for r in selected:
        fid=r['target'];y=q4raw[fid].to_numpy();local=joblib.load(out/'models'/f'{fid}_local.joblib');shared=joblib.load(out/'models'/f'{fid}_sharing.joblib')
        for origin in ['2024-09-30','2024-11-10','2024-12-28']:
            date=pd.Timestamp(origin);end=int((date-pd.Timestamp('2024-01-01')).days)+1
            preds={}
            for method,model,used,recipe in [('Local',local,[],'lag1'),('Sharing',shared,r['peer_ids'],r['recipe'])]:
                p=[q4raw[peer].to_numpy()[:end] for peer in used]
                prediction,steps=forecast(model,y[:end],p,r['target_columns'],recipe,trace=True);preds[method]=prediction
                observed=frame.loc[frame.target.eq(fid)&frame.method.eq(method)&frame.origin.eq(date)].sort_values('horizon')
                path_errors.extend(np.abs(prediction-observed.prediction.to_numpy()))
                check(fid+'_'+method+'_'+origin+'_own_prediction_recursion',np.isclose(steps[1]['newest_target_input'],prediction[0]) and np.isclose(steps[2]['newest_target_input'],prediction[1]))
                check(fid+'_'+method+'_'+origin+'_unknown_peers_persist',all(np.allclose(step['peer_last_values'],[a[-1] for a in p]) for step in steps))
                # Perturb all future data, then restrict to the same origin.
                perturbed=q4raw.copy();perturbed.iloc[end:]=999999
                replay=forecast(model,perturbed[fid].to_numpy()[:end],[perturbed[peer].to_numpy()[:end] for peer in used],r['target_columns'],recipe)
                check(fid+'_'+method+'_'+origin+'_future_perturbation_invariance',np.array_equal(prediction,replay))
            gate=preds['Sharing'] if r['validation_gate_uses_sharing'] else preds['Local']
            recorded=frame.loc[frame.target.eq(fid)&frame.method.eq('Validation gate')&frame.origin.eq(date)].sort_values('horizon')
            check(fid+'_'+origin+'_gate_path_replay',np.allclose(gate,recorded.prediction,atol=1e-9))
    check('all_270_sampled_local_sharing_forecasts_replay',max(path_errors)<1e-8)
    intervals=pd.read_csv(out/'predictions/interval_predictions.csv',dtype={'target':str},parse_dates=['date','origin'])
    q=pd.read_csv(out/'diagnostics/calibration_quantiles.csv',dtype={'target':str})
    check('23085_interval_assessment_rows',len(intervals)==15*3*3*3*57 and not intervals.duplicated(['target','method','horizon','level','date']).any())
    check('calibration_available_at_all_assessment_origins',intervals.origin.min()>=pd.Timestamp('2024-10-31') and intervals.date.min()==pd.Timestamp('2024-11-03') and intervals.date.max()==pd.Timestamp('2024-12-29'))
    for record in q.itertuples():
        c=frame.loc[frame.target.eq(record.target)&frame.method.eq(record.method)&frame.horizon.eq(record.horizon)&frame.date.between(*cfg['calibration_targets'])]
        residual=np.sort(np.abs(c.actual-c.prediction));rank=int(np.ceil((len(c)+1)*record.level))
        check(f'{record.target}_{record.method}_{record.horizon}_{record.level}_quantile',len(c)==29 and record.rank==rank and np.isclose(residual[rank-1],record.quantile))
    merged=intervals.merge(q[['target','method','horizon','level','quantile']],on=['target','method','horizon','level'],validate='many_to_one')
    check('all_interval_bounds_replay',np.allclose(merged.lower,np.maximum(0,merged.prediction-merged['quantile'])) and np.allclose(merged.upper,merged.prediction+merged['quantile']))
    covered=(intervals.actual>=intervals.lower)&(intervals.actual<=intervals.upper)
    width=intervals.upper-intervals.lower
    score=width+2/(1-intervals.level)*(np.maximum(intervals.lower-intervals.actual,0)+np.maximum(intervals.actual-intervals.upper,0))
    check('all_interval_coverage_width_mis_replay',np.array_equal(covered,intervals.covered) and np.allclose(width,intervals.width) and np.allclose(score,intervals.interval_score))
    prior_intervals=pd.read_csv(source/'week 11/visualizations/predictions/prediction_intervals.csv',dtype={'facility':str},parse_dates=['date'])
    prior_local_intervals=prior_intervals.loc[prior_intervals.family.eq('ARX')&prior_intervals.information_set.eq('CNA-only')].rename(columns={'facility':'target'})
    local_interval_replay=intervals.loc[intervals.method.eq('Local')].merge(prior_local_intervals,on=['target','horizon','level','date'],suffixes=('_new','_old'),validate='one_to_one')
    check('all_7695_local_intervals_match_previous_arx',len(local_interval_replay)==7695 and all(np.allclose(local_interval_replay[c+'_new'],local_interval_replay[c+'_old'],atol=1e-8) for c in ['lower','upper','width','interval_score']))
    for suffix,keys in [('facility',['target','method','horizon','level']),('horizon',['method','horizon','level']),('overall',['method','level'])]:
        replay=intervals.groupby(keys).agg(n=('covered','size'),coverage=('covered','mean'),mean_width=('width','mean'),mis=('interval_score','mean')).sort_index()
        saved=pd.read_csv(out/'metrics'/f'interval_{suffix}.csv',dtype={'target':str}).set_index(keys).sort_index()
        check('interval_'+suffix+'_aggregate_replay',replay.index.equals(saved.index) and np.allclose(replay,saved))
    period=pd.read_csv(out/'metrics/period_h1.csv',dtype={'target':str});check('135_period_error_cells',len(period)==15*3*3)
    for label,n in [('Training',168),('Validation',92),('Q4',88)]:check(label+'_period_counts',period.loc[period.period.eq(label),'n'].eq(n).all())
    # Recompute all saved period cells, not just plotted examples.
    h1=common.loc[common.horizon.eq(1)].copy();h1['period']='Q4';all_periods=pd.concat([dev,h1],ignore_index=True)
    replay=metrics(all_periods,['target','size_group','method','period']).sort_values(['target','method','period'])
    check('all_period_mae_cells_replay',np.allclose(replay.mae,period.sort_values(['target','method','period']).mae))
    a=Assets();a.feed((reports/'week12_main_report.html').read_text());check('main_no_hyperlinks_or_external_dependencies',not a.links and not a.external and all(src.startswith('data:image/') for src in a.images))
    check('main_keeps_input_and_forecast_equations',sum(src.startswith('data:image/svg') for src in a.images)>=10)
    appendix=(reports/'week12_appendix.html').read_text();b=Assets();b.feed(appendix)
    check('appendix_keeps_full_technical_equations',sum(src.startswith('data:image/svg') for src in b.images)>=13)
    check('appendix_internal_navigation_only',all(href.startswith('#') for href in b.links) and not b.external and all(src.startswith('data:image/') for src in b.images))
    for fid in cohort.provider_id:check(fid+'_appendix_and_plot_present',f"id='target-{fid}'" in appendix and (out/'figures/appendix'/f'{fid}_periods.png').exists())
    export=json.loads((out/'audit/pdf_export.json').read_text());check('pdf_export_matches_current_html_and_pdf',export['html_sha256']==digest(reports/'week12_main_report.html') and export['pdf_sha256']==digest(reports/'week12_main_report.pdf'))
    script="from pypdf import PdfReader; import sys,json; r=PdfReader(sys.argv[1]); texts=[p.extract_text() or '' for p in r.pages]; print(json.dumps(dict(pages=len(r.pages),page_texts=texts,page_images=[len(p.images) for p in r.pages],text='\\n'.join(texts),links=sum(bool(a.get_object().get('/A')) for p in r.pages for a in p.get('/Annots',[])))))"
    completed=subprocess.run([str(pdf_python),'-c',script,str(reports/'week12_main_report.pdf')],capture_output=True,text=True,check=True);pdf=json.loads(completed.stdout)
    check('pdf_no_link_actions',pdf['links']==0)
    check('pdf_has_main_findings_and_cases',all(s in pdf['text'] for s in ['9.107','9.123','106055','105149','93.411']))
    check('pdf_no_machine_paths','/Users/' not in pdf['text'] and 'file:///' not in pdf['text'])
    main_md=(reports/'week12_main_report.md').read_text()
    section6=main_md.split('## 6. Where sharing helps and where it hurts',1)[1].split('## 7.',1)[0]
    check('main_section6_restores_gain_heatmap_before_absolute_errors',section6.index('02_target_horizon_gains.png')<section6.index('03_training_validation_q4.png'))
    check('section2_starts_on_page2_not_page1','2. What information is being added?' not in pdf['page_texts'][0] and '2. What information is being added?' in pdf['page_texts'][1])
    for number,fid,kind in [(1,'106055','gain'),(2,'105149','loss')]:
        heading=f'Case {number}. Largest H1 {kind}: target {fid}'
        pages=[i for i,text in enumerate(pdf['page_texts']) if heading in text]
        check(f'{fid}_case_table_plot_and_lesson_stay_together',len(pages)==1 and f'At {fid},' in pdf['page_texts'][pages[0]] and 'Training H1 MAE' in pdf['page_texts'][pages[0]] and pdf['page_images'][pages[0]]>=1)
    interval_pages=[i for i,text in enumerate(pdf['page_texts']) if 'H1 intervals for all 15 targets' in text]
    check('larger_all_target_interval_figure_has_its_own_page',len(interval_pages)==1 and pdf['page_images'][interval_pages[0]]==1 and 'Each row is one of the 15 targets at H1.' in pdf['page_texts'][interval_pages[0]])
    check('main_uses_readable_interval_figure',(out/'figures/08_interval_targets_h1_readable.png').is_file() and '08_interval_targets_h1_readable.png' in main_md)
    gate=pd.read_csv(out/'diagnostics/gate_target_outcomes.csv',dtype={'target':str})
    gate_table=pd.read_csv(out/'metrics/gate_decision_table.csv').set_index('Q3 decision')
    check('gate_table_2_7_4_2',gate_table.loc['Use sharing'].tolist()==[2,7] and gate_table.loc['Keep local'].tolist()==[4,2])
    h1=pd.read_csv(out/'metrics/paired_gains.csv',dtype={'target':str}).query('horizon == 1').set_index('target')
    rec={r['target']:r for r in selected}
    check('all_gate_decisions_and_q4_outcomes_replay',len(gate)==15 and all(
        r.q3_decision==('Use sharing' if rec[r.target]['validation_gate_uses_sharing'] else 'Keep local')
        and np.isclose(r.q4_h1_gain,h1.loc[r.target,'gain'])
        and r.q4_outcome==('Sharing better' if r.q4_h1_gain>1e-8 else 'Sharing worse' if r.q4_h1_gain< -1e-8 else 'Tie') for r in gate.itertuples()))
    example=rec['106055']
    check('concrete_input_example_matches_frozen_selection',example['peer_ids']==['105237'] and example['target_columns']==list(range(14)) and example['recipe']=='lag1' and example['feature_count']==15 and example['alpha']==100)
    for horizon in [1,2,3]:
        check(f'all_target_interval_figure_h{horizon}',(out/'figures'/f'07_interval_targets_h{horizon}.png').is_file())
    check('review_findings_in_pdf',all(s in pdf['text'] for s in ['105237','only two','seven become worse','65%','do not correspond directly']))
    # Evaluate once, report from saved outputs: data/model artifacts are not overwritten here.
    check('previous_week_still_unchanged',frozen_files_match(source, protocol['prior_week_hashes']))
    record=dict(checked_utc=datetime.now(timezone.utc).isoformat(),all_passed=True,checks=checks,pdf_pages=pdf['pages'],
                versions=dict(python=sys.version,**{name:version(name) for name in ['numpy','pandas','scipy','scikit-learn','matplotlib','joblib']}),
                source_hashes=sources(),code_hashes={str(p.relative_to(output)):digest(p) for p in (output/'week 12/code').rglob('*') if p.is_file() and '__pycache__' not in p.parts},
                output_hashes={str(p.relative_to(output)):digest(p) for folder in [out,reports] for p in folder.rglob('*') if p.is_file() and p.name not in ['validation_checks.json','review_validation_checks.json','delivery_manifest.json','delivery_checks.json']})
    record['original_validation_audit_sha256']=digest(out/'audit/validation_checks.json')
    record['audit_role']='Current reviewed delivery; original modelling audit is preserved, not replaced'
    write_json(out/'audit/review_validation_checks.json',record)
    print(f'Passed {len(checks)} checks; all local controls and saved results reproduced; PDF {pdf["pages"]} pages; older files unchanged.',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source-root',type=Path,required=True);p.add_argument('--output-root',type=Path,default=Path(__file__).resolve().parents[2]);p.add_argument('--pdf-python',type=Path,default=Path(sys.executable));a=p.parse_args();validate(a.source_root,a.output_root,a.pdf_python)
