#!/usr/bin/env python3
"""prepare -> select/freeze -> evaluate -> intervals. No old outputs are edited."""
import os,sys
sys.dont_write_bytecode=True
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS']: os.environ.setdefault(name,'1')
from pathlib import Path
import argparse,json,subprocess
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import joblib
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
from week12_core import *
from layout_support import frozen_files_match, remap
HERE=Path(__file__).resolve().parent
def now(): return datetime.now(timezone.utc).isoformat()
def sources(): return {str(p.relative_to(HERE)):digest(p) for p in [HERE/'week12_core.py',HERE/'run_week12.py',HERE/'config/week12_config.json']}
def prior_hashes(root):
    folders=['week 11/code','week 11/documents','week 11/visualizations']
    return {str(p.relative_to(root)):digest(p) for folder in folders for p in sorted((root/folder).rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name!='.DS_Store'}
def verify(root,out):
    record=json.loads((out/'audit/protocol.json').read_text())
    assert frozen_files_match(root, record['method_hashes'], HERE),'Method changed after protocol freeze or recorded layout migration'
    assert frozen_files_match(root, record['prior_week_hashes']),'Previous week changed beyond recorded layout migration'
    for name,value in record['data_hashes'].items(): assert digest(root/name)==value,'Data changed'
    record['config'] = remap(root, record['config'])
    return record
def folders(output):
    out=output/'week 12/visualizations'
    for f in ['audit','clustering','selection','models','predictions','metrics','diagnostics','figures/appendix']: (out/f).mkdir(parents=True,exist_ok=True)
    return out
def prepare(root,out,cfg):
    if (out/'audit/protocol.json').exists(): raise RuntimeError('Protocol exists; choose a separate output root')
    cohort=pd.read_csv(root/cfg['cohort'],dtype={'provider_id':str});assert len(cohort)==15
    cohort.to_csv(out/'diagnostics/cohort.csv',index=False)
    old_matrix=root/'week 9/visualizations/rolling_origin_2024/similarity_matrices/cna_jul_sep_2024_composite.npy'
    old_assign=root/'week 9/visualizations/rolling_origin_2024/cluster_assignments_candidates.csv'
    git=subprocess.run(['git','rev-parse','HEAD'],cwd=root,capture_output=True,text=True).stdout.strip()
    dirty=subprocess.run(['git','status','--porcelain'],cwd=root,capture_output=True,text=True).stdout.strip()
    record=dict(created_utc=now(),config=cfg,seed=cfg['seed'],git_commit=git,git_dirty=bool(dirty),method_hashes=sources(),
                prior_week_hashes=prior_hashes(root),data_hashes={f'dataset/pbj_data_florida_with_rating_q{q}_2024.csv':digest(root/'dataset'/f'pbj_data_florida_with_rating_q{q}_2024.csv') for q in [1,2,3,4]},
                clustering_audit=dict(old_similarity_window=['2024-07-01','2024-09-30'],old_weights=[.25,.10,.65],
                  old_universe_used_q4_availability=True,old_selected_cluster_count_20_used_q4_scores=True,
                  old_matrix_sha256=digest(old_matrix),old_assignments_sha256=digest(old_assign),
                  action='Rebuild Jan-Jun distances and complete-linkage clusters at fixed default K=25, no Q4 eligibility or tuning'),
                q4_loaded_for_new_experiment=False,retrospective=True)
    write_json(out/'audit/protocol.json',record)
    d=load(root,[1,2,3]);dates=pd.date_range('2024-01-01','2024-09-30')
    pivot=d.pivot(index='date',columns='PROVNUM',values='y').reindex(dates)
    assert set(cohort.provider_id)<=set(pivot.columns)
    train=pivot.iloc[:182]
    train_ok=train.notna().all()&(train>=0).all()&(train.eq(0).mean()<=cfg['maximum_zero_fraction'])&(train.std(ddof=0)>1e-8)
    eligible=pivot.notna().all()&(pivot>=0).all()&(pivot.eq(0).mean()<=cfg['maximum_zero_fraction'])
    ids=sorted(train_ok.index[train_ok]);raw=train[ids].to_numpy().T
    z=(raw-raw.mean(axis=1,keepdims=True))/raw.std(axis=1,keepdims=True)
    dtw=dtw_matrix(z,cfg['dtw_window'])
    corr=np.clip(np.nan_to_num(1-np.corrcoef(z),nan=1.),0,2);np.fill_diagonal(corr,0)
    level=np.abs(raw.mean(axis=1)[:,None]-raw.mean(axis=1)[None,:])
    weights=cfg['distance_weights'];distance=weights['dtw']*normalize(dtw)+weights['correlation']*normalize(corr)+weights['level']*normalize(level)
    distance=(distance+distance.T)/2;np.fill_diagonal(distance,0)
    for name,a in [('dtw',dtw),('correlation',corr),('level',level),('composite',distance)]: np.save(out/'clustering'/f'{name}.npy',a)
    labels=fcluster(linkage(squareform(distance,checks=False),method='complete'),t=cfg['cluster_count'],criterion='maxclust')
    assignments=pd.DataFrame(dict(facility=ids,cluster=labels,eligible_peer=[bool(eligible[fid]) for fid in ids]))
    assignments['cluster_size']=assignments.cluster.map(assignments.cluster.value_counts())
    assignments.to_csv(out/'clustering/assignments.csv',index=False)
    names=d.sort_values('date').groupby('PROVNUM').PROVNAME.last().to_dict()
    index={fid:i for i,fid in enumerate(ids)};lookup=assignments.set_index('facility')
    old=pd.read_csv(old_assign,dtype={'facility_id':str});old=old.loc[old.n_clusters.eq(25)].set_index('facility_id')
    peers=[];target_rows=[]
    for target in cohort.itertuples():
        fid=target.provider_id;assert fid in index and eligible[fid]
        cluster=int(lookup.loc[fid,'cluster'])
        pool=[peer for peer in ids if peer!=fid and int(lookup.loc[peer,'cluster'])==cluster and eligible[peer]]
        pool.sort(key=lambda peer:(float(distance[index[fid],index[peer]]),peer))
        if not pool: raise ValueError(f'No eligible same-cluster peer for {fid}')
        for rank,peer in enumerate(pool,1):
            peers.append(dict(target=fid,peer=peer,peer_name=names[peer],cluster=cluster,rank=rank,distance=float(distance[index[fid],index[peer]]),
                              eligible_through='2024-09-30',distance_data_end='2024-06-30',candidate=rank<=2))
        target_rows.append(dict(target=fid,size_group=target.size_group,certified_beds=target.certified_beds,cluster=cluster,
                           old_jul_sep_cluster25=int(old.loc[fid,'cluster']) if fid in old.index else None,
                           eligible_peers=len(pool),candidate_peers=';'.join(pool[:2])))
    pd.DataFrame(peers).to_csv(out/'clustering/eligible_peer_memberships.csv',index=False)
    pd.DataFrame(target_rows).to_csv(out/'clustering/target_membership.csv',index=False)
    pivot.to_csv(out/'diagnostics/development_cna.csv')
    quality=pd.DataFrame(dict(facility=pivot.columns,complete_jan_jun=train.notna().all().values,cluster_eligible=train_ok.values,
                             complete_jan_sep=pivot.notna().all().values,peer_eligible=eligible.values))
    quality.to_csv(out/'diagnostics/development_eligibility.csv',index=False)
    write_json(out/'audit/prepare_complete.json',dict(completed_utc=now(),cluster_facilities=len(ids),eligible_peers=int(assignments.eligible_peer.sum()),
              number_of_clusters=int(assignments.cluster.nunique()),cluster_sha256=digest(out/'clustering/assignments.csv'),matrix_sha256=digest(out/'clustering/composite.npy')))
    verify(root,out);print('Prepared clusters and eligible peers using development data only.',flush=True)
def select(root,out,cfg):
    verify(root,out)
    if (out/'audit/point_setup_frozen.json').exists(): raise RuntimeError('Selection already frozen')
    d=pd.read_csv(out/'diagnostics/development_cna.csv',index_col=0,parse_dates=True)
    cohort=pd.read_csv(out/'diagnostics/cohort.csv',dtype={'provider_id':str})
    peers=pd.read_csv(out/'clustering/eligible_peer_memberships.csv',dtype={'target':str,'peer':str})
    baseline=json.loads((root/cfg['baseline_selections']).read_text())
    olddev=pd.concat([pd.read_csv(root/'week 11/visualizations/diagnostics'/f'{fid}_development_predictions.csv',dtype={'facility':str}) for fid in cohort.provider_id])
    all_candidates=[];selected=[];development=[];replays=[]
    for target in cohort.itertuples():
        fid=target.provider_id;y=d[fid].to_numpy();labels=d.index[14:];yt=y[14:182];yv=y[182:]
        base=next(r for r in baseline if r['facility']==fid and r['family']=='ARX' and r['information_set']=='CNA-only')
        columns=[TARGET_NAMES.index(n) for n in base['feature_names']];alpha=base['setting']['alpha']
        x=design(y,[],columns,'lag1');initial=fit(x[:168],yt,alpha);vp=predict(initial,x[168:]);local_score=float(np.mean(np.abs(yv-vp)))
        original=olddev.loc[olddev.facility.eq(fid)&olddev.family.eq('ARX')&olddev.information_set.eq('CNA-only')]
        local_dev=np.r_[predict(initial,x[:168]),vp]
        delta=float(np.max(np.abs(original.prediction.to_numpy()-local_dev)));assert delta<1e-8
        replays.append(dict(target=fid,stage='Training/Validation',maximum_prediction_difference=delta))
        candidates=peers.loc[peers.target.eq(fid)&peers.candidate].sort_values('rank').peer.tolist()
        best=None
        for k in cfg['peer_counts']:
            if k>len(candidates):continue
            used=candidates[:k];p=[d[peer].to_numpy() for peer in used]
            for recipe in cfg['peer_recipes']:
                xpeer=design(y,p,columns,recipe);model=fit(xpeer[:168],yt,alpha);v=predict(model,xpeer[168:])
                score=float(np.mean(np.abs(yv-v)));record=dict(target=fid,peer_count=k,peer_ids=used,recipe=recipe,alpha=alpha,
                        target_features=base['feature_names'],target_columns=columns,validation_mae=score,
                        feature_count=len(columns)+k*(2 if recipe=='lag1_mean7' else 1))
                all_candidates.append(record)
                if best is None or score<best[0]['validation_mae']-1e-12:best=(record,model,xpeer,v)
        record,shared_initial,shared_x,shared_v=best
        gate=record['validation_mae']<local_score-1e-12
        record.update(local_validation_mae=local_score,validation_gate_uses_sharing=bool(gate),size_group=target.size_group,
                      selection_end='2024-09-30',parameter_refit_end='2024-09-30',maximum_peer_count=len(candidates))
        final_local=fit(x,y[14:],alpha);final_sharing=fit(shared_x,y[14:],alpha)
        joblib.dump(final_local,out/'models'/f'{fid}_local.joblib',compress=3)
        joblib.dump(final_sharing,out/'models'/f'{fid}_sharing.joblib',compress=3)
        selected.append(record)
        for method,predictions in [('Local',local_dev),('Sharing',np.r_[predict(shared_initial,shared_x[:168]),shared_v]),('Validation gate',np.r_[predict(shared_initial,shared_x[:168]),shared_v] if gate else local_dev)]:
            for date,actual,prediction in zip(labels,y[14:],predictions):
                development.append(dict(target=fid,size_group=target.size_group,method=method,date=date,actual=actual,prediction=prediction,
                              period='Training' if date<=pd.Timestamp('2024-06-30') else 'Validation',parameter_fit_end='2024-06-30',max_input_date=date-pd.Timedelta(days=1)))
        print(f'{fid}: local Q3 {local_score:.3f}; sharing {record["validation_mae"]:.3f}; peers {record["peer_ids"]}',flush=True)
    write_json(out/'selection/candidates.json',all_candidates);write_json(out/'selection/selected.json',selected)
    pd.DataFrame(development).to_csv(out/'diagnostics/development_predictions.csv',index=False)
    pd.DataFrame(replays).to_csv(out/'audit/local_development_replay.csv',index=False)
    verify(root,out)
    write_json(out/'audit/point_setup_frozen.json',dict(frozen_utc=now(),protocol_sha256=digest(out/'audit/protocol.json'),method_hashes=sources(),
       selected_sha256=digest(out/'selection/selected.json'),model_hashes={p.name:digest(p) for p in sorted((out/'models').glob('*.joblib'))},
       q4_loaded_for_new_experiment=False,primary='forced sharing',secondary='validation gate',tuning_uses='Jul-Sep H1 MAE only'))
    print('Frozen all 30 fitted models and peer choices before loading Q4.',flush=True)
def evaluate(root,out,cfg):
    verify(root,out);lock=json.loads((out/'audit/point_setup_frozen.json').read_text())
    assert lock['selected_sha256']==digest(out/'selection/selected.json')
    assert all(digest(out/'models'/p)==h for p,h in lock['model_hashes'].items())
    if (out/'predictions/daily_predictions.csv').exists():raise RuntimeError('Evaluation already saved')
    selected=json.loads((out/'selection/selected.json').read_text());d=load(root,[1,2,3,4])
    dates=pd.date_range('2024-01-01','2024-12-31');raw=d.pivot(index='date',columns='PROVNUM',values='y').reindex(dates)
    filled=raw.ffill();rows=[];traces=[];missing=[];local_replay=[]
    old=pd.read_csv(root/'week 11/visualizations/predictions/q4_daily_predictions.csv',dtype={'facility':str},parse_dates=['date','forecast_origin'])
    for r in selected:
        fid=r['target'];y=raw[fid].to_numpy();assert np.isfinite(y).all()
        used=r['peer_ids'];p=[filled[peer].to_numpy() for peer in used]
        for peer in used:
            missing.append(dict(target=fid,peer=peer,q4_missing_actuals=int(raw.loc['2024-10-01':,peer].isna().sum()),
                                rule='Causal last-observed-value carry-forward; peer not dropped or replaced after Q4 inspection'))
        models={method:joblib.load(out/'models'/f'{fid}_{method.lower()}.joblib') for method in ['Local','Sharing']}
        for origin in pd.date_range(*cfg['origins']):
            end=int((origin-dates[0]).days)+1
            local=forecast(models['Local'],y[:end],[],r['target_columns'],'lag1')
            sharing,steps=forecast(models['Sharing'],y[:end],[a[:end] for a in p],r['target_columns'],r['recipe'],trace=True)
            gate=sharing if r['validation_gate_uses_sharing'] else local
            if origin in [pd.Timestamp(cfg['origins'][0]),pd.Timestamp(cfg['origins'][1])]:
                for step in steps: traces.append(dict(target=fid,origin=origin.date().isoformat(),peer_ids=used,**step))
            for method,values in [('Local',local),('Sharing',sharing),('Validation gate',gate)]:
                for h,value in enumerate(values,1):
                    rows.append(dict(target=fid,size_group=r['size_group'],method=method,origin=origin,date=origin+pd.Timedelta(days=h),horizon=h,
                                     actual=float(y[end+h-1]),prediction=float(value),max_actual_input_date=origin,parameter_fit_end='2024-09-30'))
        ours=pd.DataFrame([row for row in rows if row['target']==fid and row['method']=='Local'])
        reference=old.loc[old.facility.eq(fid)&old.family.eq('ARX')&old.information_set.eq('CNA-only')]
        comparison=ours.merge(reference,on=['date','horizon'],suffixes=('_new','_old'))
        delta=float(np.max(np.abs(comparison.prediction_new-comparison.prediction_old)));assert len(comparison)==270 and delta<1e-8
        local_replay.append(dict(target=fid,n=270,maximum_prediction_difference=delta))
    frame=pd.DataFrame(rows);frame.to_csv(out/'predictions/daily_predictions.csv',index=False)
    common=frame.loc[frame.date.between(*cfg['common_targets'])]
    for level,keys in [('facility',['target','size_group','method','horizon']),('horizon',['method','horizon']),('overall',['method'])]:
        metrics(common,keys).to_csv(out/'metrics'/f'point_{level}.csv',index=False)
    fm=metrics(common,['target','size_group','method','horizon'])
    paired=fm.pivot(index=['target','size_group','horizon'],columns='method',values='mae').reset_index()
    paired['gain']=paired.Local-paired.Sharing;paired['gain_percent']=100*paired.gain/paired.Local
    paired['gate_gain']=paired.Local-paired['Validation gate'];paired.to_csv(out/'metrics/paired_gains.csv',index=False)
    pd.DataFrame(local_replay).to_csv(out/'audit/local_q4_replay.csv',index=False)
    pd.DataFrame(missing).to_csv(out/'diagnostics/peer_q4_missingness.csv',index=False)
    write_json(out/'audit/path_traces.json',traces)
    write_json(out/'audit/q4_evaluation.json',dict(completed_utc=now(),n=len(frame),predictions_sha256=digest(out/'predictions/daily_predictions.csv'),parameters_unchanged=all(digest(out/'models'/p)==h for p,h in lock['model_hashes'].items()),retrospective=True))
    verify(root,out);print('Saved fixed-parameter Q4 H1-H3 predictions; all Local paths reproduce the previous ARX baseline.',flush=True)
def intervals(root,out,cfg):
    verify(root,out)
    if (out/'predictions/interval_predictions.csv').exists():raise RuntimeError('Intervals already saved')
    pred=pd.read_csv(out/'predictions/daily_predictions.csv',dtype={'target':str},parse_dates=['date','origin']);rows=[];quantiles=[]
    for identity,g in pred.groupby(['target','method','horizon']):
        cal=g.loc[g.date.between(*cfg['calibration_targets'])];test=g.loc[g.date.between(*cfg['interval_targets'])]
        assert len(cal)==29 and len(test)==57 and cal.date.max()<=test.origin.min()
        residuals=np.sort(np.abs(cal.prediction-cal.actual))
        for level in cfg['interval_levels']:
            rank=int(np.ceil((len(cal)+1)*level));assert rank<=len(cal);q=float(residuals[rank-1])
            quantiles.append(dict(zip(['target','method','horizon'],identity),level=level,n=29,rank=rank,quantile=q,calibration_end='2024-10-31'))
            for item in test.itertuples():
                lo=max(0,item.prediction-q);hi=item.prediction+q;covered=lo<=item.actual<=hi
                score=hi-lo+2/(1-level)*(max(lo-item.actual,0)+max(item.actual-hi,0))
                rows.append(dict(target=identity[0],method=identity[1],horizon=identity[2],level=level,origin=item.origin,date=item.date,
                                 actual=item.actual,prediction=item.prediction,lower=lo,upper=hi,covered=covered,width=hi-lo,interval_score=score))
    frame=pd.DataFrame(rows);frame.to_csv(out/'predictions/interval_predictions.csv',index=False)
    pd.DataFrame(quantiles).to_csv(out/'diagnostics/calibration_quantiles.csv',index=False)
    for suffix,keys in [('facility',['target','method','horizon','level']),('horizon',['method','horizon','level']),('overall',['method','level'])]:
        frame.groupby(keys).agg(n=('covered','size'),coverage=('covered','mean'),mean_width=('width','mean'),mis=('interval_score','mean')).reset_index().to_csv(out/'metrics'/f'interval_{suffix}.csv',index=False)
    write_json(out/'audit/interval_evaluation.json',dict(completed_utc=now(),rows=len(frame),calibration='Oct 3-31',evaluation='Nov 3-Dec 29',prediction_hash=digest(out/'predictions/interval_predictions.csv')))
    print('Saved 80/90/95% intervals and facility/horizon/overall coverage, width, MIS.',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','select','evaluate','intervals']);p.add_argument('--source-root',type=Path,required=True);p.add_argument('--output-root',type=Path,default=HERE.parents[1]);a=p.parse_args()
    cfg=json.loads((HERE/'config/week12_config.json').read_text());out=folders(a.output_root)
    globals()[a.phase](a.source_root,out,cfg)
