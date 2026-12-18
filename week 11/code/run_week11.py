#!/usr/bin/env python3
"""Prepare -> Q3 selection -> freeze -> Q4 points -> later interval assessment."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import warnings
sys.dont_write_bytecode=True
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(name,'1')
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/week11-matplotlib')
import joblib
import numpy as np
import pandas as pd
from week11_features import FEATURES,NAMES,SOURCES,digest,source_hashes,load_quarters,facility_array,matrix,vector
from week11_models import FAMILIES,rank_features,recipes,fit,path,observe
from layout_support import frozen_files_match, remap

HERE=Path(__file__).resolve().parent

def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False))

def method_hashes():
    return {str(p.relative_to(HERE)):digest(p) for p in [HERE/'run_week11.py',HERE/'week11_features.py',HERE/'week11_models.py',HERE/'config/week11_config.json']}

def locations(output):
    results=output/'week 11/visualizations'
    for folder in ['audit','selection','models','diagnostics','metrics','predictions','figures/appendix']:
        (results/folder).mkdir(parents=True,exist_ok=True)
    return results

def prepare(root,output,config):
    results=locations(output)
    if (results/'audit/protocol.json').exists(): raise RuntimeError('Protocol already exists; use a new explicitly labeled run, not an overwrite')
    cohort=pd.read_csv(root/config['cohort_source'],dtype={'provider_id':str})
    if len(cohort)!=15: raise ValueError('Frozen Week 10.5 cohort must contain 15 facilities')
    data=load_quarters(root,[1,2,3],set(cohort.provider_id))
    audits=[]
    for fid in cohort.provider_id:
        values,rows=facility_array(data,fid,'2024-09-30'); audits+=rows
        if len(values)!=274: raise ValueError('Incomplete development timeline')
    cohort.to_csv(results/'diagnostics/cohort.csv',index=False)
    pd.DataFrame(audits).to_csv(results/'diagnostics/development_source_audit.csv',index=False)
    FEATURES.to_csv(results/'diagnostics/candidate_feature_dictionary.csv',index=False)
    check_feature_causality()
    git=subprocess.run(['git','rev-parse','HEAD'],cwd=root,text=True,capture_output=True)
    dirty=subprocess.run(['git','status','--porcelain'],cwd=root,text=True,capture_output=True)
    protocol=dict(created_utc=datetime.now(timezone.utc).isoformat(),status='fixed_before_week11_q4_results',config=config,
                  source_root=str(root),git_commit=git.stdout.strip() or None,git_dirty=bool(dirty.stdout.strip()),
                  historical_content_hashes=source_hashes(root),method_hashes=method_hashes(),
                  source_data_hashes={f'dataset/pbj_data_florida_with_rating_q{q}_2024.csv':digest(root/'dataset'/f'pbj_data_florida_with_rating_q{q}_2024.csv') for q in range(1,5)},
                  cohort_hash=digest(results/'diagnostics/cohort.csv'),feature_dictionary_hash=digest(results/'diagnostics/candidate_feature_dictionary.csv'),
                  q4_new_predictions_not_yet_computed=True,feature_causality_unit_check=True)
    write_json(results/'audit/protocol.json',protocol)
    print('Protocol fixed. Development data only were read; Q4 file hashed but not loaded.',flush=True)

def check_feature_causality():
    rng=np.random.default_rng(202611)
    a=rng.uniform(1,50,size=(50,len(SOURCES))); b=a.copy(); b[31:]=99999
    xa,_=matrix(a); xb,_=matrix(b)
    assert np.array_equal(xa[:18],xb[:18])
    assert len(vector(a[:30]))==90
    original=a[:30].copy(); row=original[-1].copy(); row[0]=3.
    assert np.array_equal(np.vstack([original,row])[-1,1:],original[-1,1:])

def verify_protocol(root,results,check_methods=True):
    protocol=json.loads((results/'audit/protocol.json').read_text())
    if check_methods and not frozen_files_match(root, protocol['method_hashes'], HERE): raise RuntimeError('Method code changed after protocol freeze or recorded layout migration')
    for name,expected in protocol['source_data_hashes'].items():
        if digest(root/name)!=expected: raise RuntimeError('Source data changed')
    if not frozen_files_match(root, protocol['historical_content_hashes']): raise RuntimeError('Week 10/10.5 changed beyond recorded layout migration')
    if digest(results/'diagnostics/cohort.csv')!=protocol['cohort_hash']: raise RuntimeError('Cohort changed')
    protocol['config'] = remap(root, protocol['config'])
    return protocol

def select_facility(fid,values,config,results):
    x,y=matrix(values)
    nfit=182-14
    xt,yt,xv,yv=x[:nfit],y[:nfit],x[nfit:],y[nfit:]
    candidates,selected,development,screen_rows=[],[],[],[]
    dates=pd.date_range('2024-01-15','2024-09-30')
    for family_index,family in enumerate(FAMILIES):
        seed=config['seed']+int(fid)*10+family_index
        order,scores,active=rank_features(xt,yt,family,seed)
        for i,name in enumerate(NAMES):
            screen_rows.append(dict(facility=fid,family=family,feature=name,training_score=float(scores[i]),training_nonconstant=bool(active[i]),fit_end='2024-06-30'))
        best={info:None for info in config['information_sets']}
        cache={}
        for recipe in recipes(order,active,config):
            for setting_index,setting in enumerate(config[family]):
                key=(tuple(recipe['columns']),setting_index)
                cache_hit=key in cache
                if not cache_hit:
                    try:
                        model=fit(family,xt,yt,recipe['columns'],setting,seed,config,xval=xv,yval=yv)
                        vp=model.validation(xv,yv)
                        if not np.isfinite(vp).all(): raise ValueError('Nonfinite validation predictions')
                        score=float(np.mean(np.abs(yv-vp)))
                        cache[key]=(model,vp,score,None)
                    except Exception as error:
                        cache[key]=(None,None,None,str(error))
                model,vp,score,error=cache[key]
                candidate=dict(facility=fid,family=family,seed=seed,p=recipe['p'],recipe=recipe['recipe'],
                               feature_names=[NAMES[i] for i in recipe['columns']],feature_count=len(recipe['columns']),
                               setting=setting,setting_index=setting_index,eligible_sets=recipe['eligible_sets'],validation_mae=score,
                               selected_epochs=int(model.epochs) if model else None,status='ok' if error is None else 'rejected',
                               error=error,cache_reuse=cache_hit)
                candidates.append(candidate)
                if error is not None: continue
                for info in recipe['eligible_sets']:
                    if best[info] is None or score<best[info][0]['validation_mae']-1e-12:
                        best[info]=(dict(candidate),model,vp.copy())
        for info,chosen in best.items():
            if chosen is None: raise RuntimeError(f'No valid {family} for {fid} {info}')
            record,initial,vp=chosen
            columns=[NAMES.index(name) for name in record['feature_names']]
            final=fit(family,x,y,columns,record['setting'],seed,config,epochs=record['selected_epochs'] if family=='MLP' else None,final=True)
            model_id=f'{fid}_{family}_{"cna" if info=="CNA-only" else "expanded"}'
            joblib.dump(final,results/'models'/f'{model_id}.joblib',compress=3)
            record.update(information_set=info,model_id=model_id,final_feature_rank=int(final.prep.basis.shape[1]) if final.prep.basis is not None else len(columns),
                          parameter_fit_end='2024-09-30',selector_fit_end='2024-06-30')
            # Batch filtering must agree with a prefix-only Q3 forecast.
            if family=='SARIMAX':
                assert np.allclose(vp[:7],initial.validation(xv[:7],yv[:7]),atol=1e-8)
            selected.append(record)
            initial_predictions=np.r_[initial.fitted(xt),vp]
            for date,actual,prediction in zip(dates,y,initial_predictions):
                development.append(dict(facility=fid,family=family,information_set=info,date=date,
                                        period='Training' if date<=pd.Timestamp('2024-06-30') else 'Validation',
                                        actual=float(actual),prediction=float(prediction),parameter_fit_end='2024-06-30',
                                        max_input_date=date-pd.Timedelta(days=1)))
        nbad=sum(c['status']!='ok' for c in candidates if c['family']==family)
        print(f'{fid} {family}: selected both information sets; rejected {nbad} candidates',flush=True)
    write_json(results/'selection'/f'{fid}_candidates.json',candidates)
    write_json(results/'selection'/f'{fid}_selected.json',selected)
    pd.DataFrame(development).to_csv(results/'diagnostics'/f'{fid}_development_predictions.csv',index=False)
    pd.DataFrame(screen_rows).to_csv(results/'selection'/f'{fid}_training_feature_scores.csv',index=False)
    return selected

def select(root,output,config,workers):
    results=locations(output); verify_protocol(root,results)
    if (results/'audit/point_setup_frozen.json').exists(): raise RuntimeError('Selection is already frozen')
    cohort=pd.read_csv(results/'diagnostics/cohort.csv',dtype={'provider_id':str})
    data=load_quarters(root,[1,2,3],set(cohort.provider_id))
    tasks={fid:facility_array(data,fid,'2024-09-30')[0] for fid in cohort.provider_id}
    selections=[]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures={executor.submit(select_facility,fid,a,config,results):fid for fid,a in tasks.items()}
            for future in as_completed(futures): selections+=future.result()
    selections=sorted(selections,key=lambda r:(r['facility'],r['family'],r['information_set']))
    write_json(results/'selection/selected_models.json',selections)
    verify_protocol(root,results)
    model_paths=sorted((results/'models').glob('*.joblib'))
    if len(model_paths)!=120: raise RuntimeError('Expected 120 final fitted models')
    frozen=dict(frozen_utc=datetime.now(timezone.utc).isoformat(),selected_hash=digest(results/'selection/selected_models.json'),
                method_hashes=method_hashes(),protocol_hash=digest(results/'audit/protocol.json'),
                model_hashes={p.name:digest(p) for p in model_paths},selection_used_only='Jul-Sep H1 MAE',
                final_refit_used_only='Jan-Sep',q4_new_results_seen=False)
    write_json(results/'audit/point_setup_frozen.json',frozen)
    print('FROZEN: all 120 configurations, feature lists, epochs and final-refit models; Q4 not loaded.',flush=True)

def baseline(history,name):
    a=list(history[:,0]); out=[]
    for _ in range(3):
        pred=a[-1] if name=='Persistence' else a[-7] if name=='Seasonal naive' else np.mean(a[-7:])
        pred=max(0.,float(pred)); a.append(pred); out.append(pred)
    return out

def evaluate(root,output,config):
    results=locations(output); verify_protocol(root,results)
    output_file=results/'predictions/q4_daily_predictions.csv'
    if output_file.exists(): raise RuntimeError('Q4 predictions already exist; never overwrite evaluation silently')
    frozen=json.loads((results/'audit/point_setup_frozen.json').read_text())
    if not frozen_files_match(root, frozen['method_hashes'], HERE) or frozen['selected_hash']!=digest(results/'selection/selected_models.json'): raise RuntimeError('Frozen setup changed')
    for name,expected in frozen['model_hashes'].items():
        if digest(results/'models'/name)!=expected: raise RuntimeError('Fitted model changed')
    selections=json.loads((results/'selection/selected_models.json').read_text())
    cohort=pd.read_csv(results/'diagnostics/cohort.csv',dtype={'provider_id':str})
    # This is the first phase that loads Q4 observations for the new experiment.
    data=load_quarters(root,[1,2,3,4],set(cohort.provider_id))
    rows=[]
    for facility in cohort.itertuples():
        fid=facility.provider_id; values,_=facility_array(data,fid,'2024-12-31')
        dates=pd.date_range('2024-01-01','2024-12-31')
        models={r['model_id']:(r,joblib.load(results/'models'/f"{r['model_id']}.joblib")) for r in selections if r['facility']==fid}
        state_before={key:model.estimator.params.copy() for key,(r,model) in models.items() if model.family=='SARIMAX'}
        for origin in pd.date_range(config['origin_start'],config['origin_end']):
            index=int((origin-pd.Timestamp('2024-01-01')).days)
            history=values[:index+1]
            for model_id,(record,model) in models.items():
                predictions=path(model,history,3)
                if not np.isfinite(predictions).all(): raise ValueError('Nonfinite Q4 forecast; do not publish')
                for h,prediction in enumerate(predictions,1):
                    rows.append(dict(facility=fid,size_group=facility.size_group,family=record['family'],information_set=record['information_set'],model_id=model_id,
                                     forecast_origin=origin,date=dates[index+h],horizon=h,actual=float(values[index+h,0]),prediction=float(prediction),
                                     max_actual_input_date=origin,parameter_fit_end='2024-09-30',future_covariate_rule='origin persistence',
                                     path_inputs='actual through origin; own CNA predictions afterwards'))
                observe(model,history,float(values[index+1,0]))
            for name in ['Persistence','Seasonal naive','Rolling mean 7']:
                for h,prediction in enumerate(baseline(history,name),1):
                    rows.append(dict(facility=fid,size_group=facility.size_group,family=name,information_set='Baseline',model_id=f'{fid}_{name}',
                                     forecast_origin=origin,date=dates[index+h],horizon=h,actual=float(values[index+h,0]),prediction=prediction,
                                     max_actual_input_date=origin,parameter_fit_end='No fitted parameters',future_covariate_rule='Not used',
                                     path_inputs='actual through origin; own CNA predictions afterwards'))
        for key,params in state_before.items(): assert np.array_equal(params,models[key][1].estimator.params)
        print(f'Q4 frozen evaluation completed: {fid}',flush=True)
    frame=pd.DataFrame(rows)
    frame.to_csv(output_file,index=False)
    write_json(results/'audit/q4_evaluation.json',dict(completed_utc=datetime.now(timezone.utc).isoformat(),prediction_hash=digest(output_file),
                frozen_setup_hash=digest(results/'audit/point_setup_frozen.json'),parameters_unchanged=True,retrospective=True,rows=len(frame)))
    build_metrics(frame,results,config)
    verify_protocol(root,results)

def summarize(frame,keys):
    rows=[]
    for values,g in frame.groupby(keys,sort=True):
        if not isinstance(values,tuple): values=(values,)
        error=g.actual-g.prediction
        eligible=g.actual>1.
        rows.append(dict(zip(keys,values),n=len(g),mae=float(error.abs().mean()),rmse=float(np.sqrt(np.mean(error**2))),
                         mape=float((error[eligible].abs()/g.loc[eligible,'actual']).mean()*100) if eligible.any() else None,
                         mape_n=int(eligible.sum()),mape_excluded=int((~eligible).sum()),bias_actual_minus_prediction=float(error.mean())))
    return pd.DataFrame(rows)

def build_metrics(frame,results,config):
    dates=pd.to_datetime(frame.date)
    common=frame.loc[dates.between(config['common_target_start'],config['common_target_end'])].copy()
    for scope,subset in [('common_targets',common),('all_origins',frame)]:
        for level,keys in [('facility',['facility','size_group','family','information_set','horizon']),('horizon',['family','information_set','horizon']),('overall',['family','information_set'])]:
            summarize(subset,keys).to_csv(results/'metrics'/f'{scope}_{level}.csv',index=False)
    table=summarize(common.loc[common.information_set.ne('Baseline')],['facility','size_group','family','information_set','horizon'])
    paired=table.pivot(index=['facility','size_group','family','horizon'],columns='information_set',values='mae').reset_index()
    paired['improvement_cna_minus_expanded']=paired['CNA-only']-paired.Expanded
    paired.to_csv(results/'metrics/paired_information_gain.csv',index=False)

def intervals(root,output,config):
    results=locations(output); verify_protocol(root,results)
    if (results/'predictions/prediction_intervals.csv').exists(): raise RuntimeError('Intervals already saved')
    frame=pd.read_csv(results/'predictions/q4_daily_predictions.csv',parse_dates=['date','forecast_origin'],dtype={'facility':str})
    spec=config['intervals']; rows=[]; quantiles=[]
    for keys,g in frame.loc[frame.information_set.ne('Baseline')].groupby(['facility','family','information_set','horizon']):
        calibration=g.loc[g.date.between(spec['calibration_target_start'],spec['calibration_target_end'])]
        test=g.loc[g.date.between(spec['evaluation_target_start'],spec['evaluation_target_end'])]
        assert test.forecast_origin.min()>=pd.Timestamp(spec['minimum_evaluation_origin'])
        assert calibration.date.max()<=test.forecast_origin.min()
        residuals=np.sort(np.abs(calibration.actual-calibration.prediction).to_numpy())
        for level in spec['levels']:
            rank=int(np.ceil((len(residuals)+1)*level))
            q=float(residuals[rank-1]) if rank<=len(residuals) else np.inf
            if not np.isfinite(q): raise ValueError('Not enough calibration observations for finite interval')
            quantiles.append(dict(zip(['facility','family','information_set','horizon'],keys),level=level,n_calibration=len(residuals),order_statistic_rank=rank,absolute_residual_quantile=q,
                                  maximum_calibration_target=calibration.date.max().date().isoformat()))
            for item in test.itertuples():
                lo,hi=max(0.,item.prediction-q),item.prediction+q
                score=hi-lo+(2/(1-level))*max(lo-item.actual,0)+(2/(1-level))*max(item.actual-hi,0)
                rows.append(dict(facility=keys[0],family=keys[1],information_set=keys[2],horizon=int(keys[3]),level=level,forecast_origin=item.forecast_origin,date=item.date,
                                 actual=item.actual,prediction=item.prediction,lower=lo,upper=hi,covered=lo<=item.actual<=hi,width=hi-lo,interval_score=score,
                                 maximum_calibration_target=spec['calibration_target_end']))
    output_frame=pd.DataFrame(rows)
    output_frame.to_csv(results/'predictions/prediction_intervals.csv',index=False)
    pd.DataFrame(quantiles).to_csv(results/'diagnostics/interval_calibration_quantiles.csv',index=False)
    for name,keys in [('facility',['facility','family','information_set','horizon','level']),('horizon',['family','information_set','horizon','level']),('overall',['family','information_set','level'])]:
        summary=output_frame.groupby(keys,as_index=False).agg(n=('covered','size'),coverage=('covered','mean'),mean_width=('width','mean'),mis=('interval_score','mean'))
        summary.to_csv(results/'metrics'/f'interval_{name}.csv',index=False)
    print('Intervals saved: October calibration, Nov 3-Dec 29 assessment, no point-model changes.',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['prepare','select','evaluate','intervals'])
    parser.add_argument('--source-root',type=Path,default=HERE.parents[1])
    parser.add_argument('--output-root',type=Path)
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    output=args.output_root or args.source_root
    config=json.loads((HERE/'config/week11_config.json').read_text())
    if config['mape_actual_threshold']!=1.: raise ValueError('MAPE implementation and configured threshold must agree')
    if args.phase=='prepare': prepare(args.source_root,output,config)
    elif args.phase=='select': select(args.source_root,output,config,args.workers)
    elif args.phase=='evaluate': evaluate(args.source_root,output,config)
    else: intervals(args.source_root,output,config)
