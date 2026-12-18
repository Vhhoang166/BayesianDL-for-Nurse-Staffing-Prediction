"""Fit Q3-selected matched Local/Global models, then evaluate retrospective Q4."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from torch import nn

WINDOW = 14
SEEDS = (17, 41, 73)
GRID = {'Ridge AR': (1, 100), 'Random forest': (3, 8), 'MLP': (8, 16),
        'LSTM': (8, 16), 'CNN': (8, 16)}
NEURAL = {'MLP', 'LSTM', 'CNN'}
EPOCHS = 30
Q3 = ('2024-07-03', '2024-09-30')
Q4 = ('2024-10-03', '2024-12-29')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def source(root, q):
    return root / f'dataset/pbj_data_florida_with_rating_q{q}_2024.csv'


def data(root, quarters, ids):
    frames = []
    for q in quarters:
        f = pd.read_csv(source(root, q), usecols=['PROVNUM', 'WorkDate', 'MDScensus', 'Hrs_CNA'], dtype={'PROVNUM': str})
        f = f.loc[f.PROVNUM.isin(ids)].copy()
        f['date'] = pd.to_datetime(f.WorkDate.astype(str), format='%Y%m%d')
        assert f.MDScensus.gt(0).all() and f.Hrs_CNA.ge(0).all()
        f['y'] = 60 * f.Hrs_CNA / f.MDScensus
        frames.append(f)
    joined = pd.concat(frames)
    assert not joined.duplicated(['PROVNUM', 'date']).any()
    y = joined.pivot(index='date', columns='PROVNUM', values='y').reindex(columns=ids)
    assert y.index.equals(pd.date_range(y.index.min(), y.index.max())) and np.isfinite(y).all().all()
    return y, joined


def design(y, ids, cutoff):
    xs, ys, fs = [], [], []
    for fid in ids:
        s = y.loc[:cutoff, fid].to_numpy()
        windows = np.lib.stride_tricks.sliding_window_view(s, WINDOW + 1)
        xs.append(windows[:, :-1]); ys.append(windows[:, -1]); fs += [fid] * len(windows)
    return np.concatenate(xs), np.concatenate(ys), np.asarray(fs)


def extras(x, ids, scenario, static):
    if scenario == 'engineered':
        w = x[:, -7:]
        return np.column_stack([w.mean(1), x.mean(1), w.std(1), np.ptp(w, axis=1)])
    if scenario == 'static':
        return np.array([static[fid] for fid in ids]).reshape(-1, 1)
    return np.empty((len(x), 0))


class Network(nn.Module):
    def __init__(self, family, width, extra_count):
        super().__init__()
        self.family = family
        if family == 'MLP':
            self.encoder = nn.Sequential(nn.Linear(WINDOW, width), nn.ReLU())
            size = width
        elif family == 'LSTM':
            self.encoder = nn.LSTM(input_size=1, hidden_size=width, batch_first=True)
            size = width
        else:
            self.encoder = nn.Sequential(nn.Conv1d(1, width, 3, padding=1), nn.ReLU(), nn.Flatten())
            size = width * WINDOW
        self.head = nn.Linear(size + extra_count, 1)

    def forward(self, x, e):
        if self.family == 'LSTM':
            v = self.encoder(x.unsqueeze(-1))[0][:, -1]
        elif self.family == 'CNN':
            v = self.encoder(x.unsqueeze(1))
        else:
            v = self.encoder(x)
        return self.head(torch.cat([v, e], dim=1)).squeeze(1)


def fit(x, y, e, family, setting, seed):
    norm = dict(xm=float(x.mean()), xs=max(float(x.std()), 1e-8),
                ym=float(y.mean()), ys=max(float(y.std()), 1e-8),
                em=e.mean(0), es=np.maximum(e.std(0), 1e-8))
    x, e = transform(norm, x, e)
    target = (y - norm['ym']) / norm['ys']
    if family == 'Ridge AR':
        model = Ridge(alpha=setting).fit(np.column_stack([x,e]), target)
    elif family == 'Random forest':
        model = RandomForestRegressor(n_estimators=80, min_samples_leaf=setting,
                                      max_features=1.0, random_state=seed, n_jobs=1)
        model.fit(np.column_stack([x,e]), target)
    else:
        torch.manual_seed(seed)
        model = Network(family, setting, e.shape[1])
        optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.001)
        x, e, target = [torch.as_tensor(a, dtype=torch.float32) for a in (x, e, target)]
        rng = torch.Generator().manual_seed(seed+1)
        for _ in range(EPOCHS):
            for ix in torch.randperm(len(x), generator=rng).split(64):
                optimizer.zero_grad()
                loss = nn.functional.mse_loss(model(x[ix],e[ix]), target[ix])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.)
                optimizer.step()
        model.eval()
    return model, norm


def transform(norm, x, e):
    return (x-norm['xm'])/norm['xs'], (e-norm['em'])/norm['es']


def predict(fitted, x, e):
    model, norm = fitted
    x,e = transform(norm,x,e)
    if isinstance(model, nn.Module):
        with torch.inference_mode():
            p = model(torch.as_tensor(x,dtype=torch.float32),torch.as_tensor(e,dtype=torch.float32)).numpy()
    else:
        p = model.predict(np.column_stack([x,e]))
    return np.maximum(0., norm['ym'] + norm['ys']*p)


def histories(y, ids, limits, h):
    dates = pd.date_range(*limits)
    origins = dates-pd.to_timedelta(h,unit='D')
    # Only the final index at the origin is observed. Nothing beyond enters x.
    positions = y.index.get_indexer(origins)
    assert positions.min() >= WINDOW-1
    ix = positions[:,None]-np.arange(WINDOW-1,-1,-1)
    x = np.vstack([y[fid].to_numpy()[ix] for fid in ids])
    fs = np.repeat(ids,len(dates))
    return x,fs,dates,origins


def forecast(fitted, x, fs, h, scenario, static):
    for _ in range(h):
        p = predict(fitted,x,extras(x,fs,scenario,static))
        x = np.column_stack([x[:,1:],p])
    return p


def evaluate(fitted,y,ids,limits,scenario,static):
    for h in (1,2,3):
        x,fs,dates,origins = histories(y,ids,limits,h)
        p = forecast(fitted,x,fs,h,scenario,static)
        yield pd.DataFrame(dict(facility=fs,date=np.tile(dates,len(ids)),origin=np.tile(origins,len(ids)),
                                horizon=h,actual=y.loc[dates,ids].to_numpy().T.ravel(),prediction=p))


def settings(family):
    return SEEDS if family in NEURAL else SEEDS[:1]


def split_design(y,ids,cutoff,scope):
    return [(fid, [fid], design(y,[fid],cutoff)) for fid in ids] if scope=='Local' else [('pooled',ids,design(y,ids,cutoff))]


def score_rows(frame,keys):
    f=frame.assign(abs_error=(frame.actual-frame.prediction).abs())
    f['ape']=100*f.abs_error/f.actual.where(f.actual>1)
    return f.groupby(keys,sort=False,as_index=False).agg(mae=('abs_error','mean'),mape=('ape','mean'),
                                                        n=('actual','size'),mape_n=('ape','count'))


def run(root,out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True, exist_ok=True)
    assert not (out/'protocol.json').exists(), 'Choose a fresh output directory; existing runs are immutable.'
    models=out/'models'; models.mkdir()
    cohort=root/'week 12/visualizations/diagnostics/cohort.csv'
    ids=pd.read_csv(cohort,dtype={'provider_id':str}).provider_id.tolist()
    assert len(ids)==len(set(ids))==15
    pre={str(p.relative_to(root)):sha(p) for p in [cohort,*[source(root,q) for q in range(1,4)]]}
    dump(out/'protocol.json',dict(ids=ids,window=WINDOW,initial_end='2024-06-30',refit_end='2024-09-30',
         q3_targets=Q3,q4_targets=Q4,grid=GRID,seeds=SEEDS,epochs=EPOCHS,batch=64,train_inputs_sha256=pre,
         code_sha256=sha(Path(__file__)),versions=dict(torch=str(torch.__version__),pandas=pd.__version__,
         numpy=np.__version__,sklearn=sklearn.__version__),q4_retrospective=True,
         selection='minimize mean Q3 MAE across 3 horizons, 15 facilities, both scopes, and seeds; ties use grid order',
         extra_scenarios='Use raw selected setting; no separate tuning. MLP engineered both scopes; Jan 1 census all Global families.'))
    dev,raw=data(root,[1,2,3],ids)
    static=raw.loc[raw.date.eq('2024-01-01')].set_index('PROVNUM').MDScensus.astype(float).to_dict()
    assert set(static)==set(ids)
    dump(out/'static_inputs.json',{'field':'MDScensus','observed':'2024-01-01','values':static})
    for cut,expected in [('2024-06-30',168),('2024-09-30',260)]:
        x,y,fs=design(dev,ids,cut)
        assert len(x)==len(y)==len(fs)==15*expected
        for fid in ids:
            s=dev.loc[:cut,fid].to_numpy()
            assert np.array_equal(x[fs==fid][0],s[:14]) and np.array_equal(y[fs==fid],s[14:])
    tuning=[];chosen={}
    for family, grid in GRID.items():
        for candidate in grid:
            for scope in ['Local','Global']:
                for seed in settings(family):
                    parts=[]
                    for unit,eval_ids,(x,y,fs) in split_design(dev,ids,'2024-06-30',scope):
                        m=fit(x,y,extras(x,fs,'raw',static),family,candidate,seed)
                        parts.extend(evaluate(m,dev,eval_ids,Q3,'raw',static))
                    scores=score_rows(pd.concat(parts),['facility','horizon'])
                    tuning.extend(scores.assign(family=family,candidate=candidate,scope=scope,seed=seed).to_dict('records'))
            print(f'Validated {family}, setting {candidate}',flush=True)
        scores=pd.DataFrame(tuning).query('family == @family').groupby('candidate').mae.mean()
        chosen[family]=min(grid,key=lambda c:scores[c])
    pd.DataFrame(tuning).to_csv(out/'q3_candidate_scores.csv',index=False)
    dump(out/'q3_selection_lock.json',dict(chosen=chosen,protocol_sha256=sha(out/'protocol.json'),
                                          candidate_scores_sha256=sha(out/'q3_candidate_scores.csv'),q4_loaded=False))
    fitted=[];registry=[]
    for family in GRID:
        designs=[('raw','Local'),('raw','Global'),('static','Global')]
        if family=='MLP':designs += [('engineered','Local'),('engineered','Global')]
        for scenario,scope in designs:
            for seed in settings(family):
                for unit,eval_ids,(x,y,fs) in split_design(dev,ids,'2024-09-30',scope):
                    m=fit(x,y,extras(x,fs,scenario,static),family,chosen[family],seed)
                    name=f'{family.lower().replace(" ","_")}_{scenario}_{scope.lower()}_{unit}_{seed}'
                    if family in NEURAL:
                        file=models/(name+'.pt')
                        torch.save(m[0].state_dict(),file)
                    else:
                        file=models/(name+'.joblib'); joblib.dump(m[0],file,compress=3)
                    registry.append(dict(family=family,scenario=scenario,scope=scope,unit=unit,seed=seed,
                                         training_rows=len(y),setting=chosen[family],path=file.name,sha256=sha(file),
                                         scaler={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in m[1].items()}))
                    fitted.append((family,scenario,scope,seed,eval_ids,m))
            print(f'Refit {family}, {scenario}, {scope}',flush=True)
    dump(out/'q4_model_lock.json',dict(models=registry,selection_sha256=sha(out/'q3_selection_lock.json'),q4_loaded=False))
    q4_hash=sha(source(root,4))
    all_y,_=data(root,[1,2,3,4],ids)
    assert sha(source(root,4))==q4_hash and all_y.loc[:dev.index.max()].equals(dev)
    pred=pd.concat([p.assign(family=family,scenario=scenario,scope=scope,seed=seed)
                    for family,scenario,scope,seed,eval_ids,m in fitted
                    for p in evaluate(m,all_y,eval_ids,Q4,scenario,static)],ignore_index=True)
    key=['family','scenario','scope','seed','facility','horizon']
    assert not pred.duplicated(key+['date']).any()
    assert pred.groupby(key).size().eq(88).all() and np.isfinite(pred.prediction).all()
    assert (pred.date-pred.origin).dt.days.eq(pred.horizon).all()
    expected=[(f,s,c,seed,fid,h) for f in GRID for s,c in [('raw','Local'),('raw','Global'),('static','Global')]+([('engineered','Local'),('engineered','Global')] if f=='MLP' else [])
              for seed in settings(f) for fid in ids for h in (1,2,3)]
    assert set(pred.groupby(key).groups)==set(expected)
    # A future perturbation at a fixed origin must leave all three predictions unchanged.
    for h in (1,2,3):
        end=pd.Timestamp(Q4[0])-pd.Timedelta(days=h)
        changed=all_y.copy(); changed.loc[changed.index>end]=99999
        a,fs,_,_=histories(all_y,ids,(Q4[0],Q4[0]),h)
        b,_,_,_=histories(changed,ids,(Q4[0],Q4[0]),h)
        assert np.array_equal(a,b)
        for family,scenario,scope,seed,eval_ids,m in fitted:
            use=np.isin(fs,eval_ids)
            assert np.array_equal(forecast(m,a[use],fs[use],h,scenario,static),forecast(m,b[use],fs[use],h,scenario,static))
    pred.to_csv(out/'q4_predictions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    metric=score_rows(pred,key)
    metric.to_csv(out/'q4_metrics_facility_seed.csv',index=False)
    m=metric.groupby(['family','scenario','scope','horizon'],as_index=False)[['mae','mape']].mean()
    m.to_csv(out/'q4_summary.csv',index=False)
    raw_m=metric.query("scenario == 'raw'").groupby(['family','facility','horizon','scope']).mae.mean().unstack()
    raw_m.assign(gain=raw_m.Local-raw_m.Global).reset_index().to_csv(out/'q4_gains.csv',index=False)
    assert all(sha(root/p)==v for p,v in pre.items())
    dump(out/'verification.json',dict(prediction_rows=len(pred),fit_instances=len(fitted),
         primary_facility_horizon_gains=len(raw_m),q4_sha256=q4_hash,source_inputs_unchanged=True,
         no_cross_facility_windows=True,complete_paired_dates=True,origin_future_perturbation_passed=True,
         point_model_lock_sha256=sha(out/'q4_model_lock.json'),prediction_sha256=sha(out/'q4_predictions.csv.gz')))
    print(f'Complete: {len(pred):,} predictions, {len(fitted)} final fits.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();run(a.root.resolve(),a.out.resolve())
