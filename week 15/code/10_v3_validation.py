"""Benchmark v3, validation stages (Oct 7 - Dec 31, 2025). Nothing from 2026 is read.

  --stage tune      Linear and tree models x {local, pooled} x small grid; CNA lags; recursive.
  --stage strategy  Direct forecasts for each tuned model and scope; keep the better strategy.
  --stage features  Pooled Ridge / random forest / XGBoost: add one feature set at a time, all sets,
                    and per-home scaling; block permutation importance on a training-only hold-out.
  --stage ts        ARIMA, SARIMA, ETS (local).
  --stage nn        GRU, 1-D CNN, Transformer (local and pooled); MLP and LSTM reuse Week 15 runs.
  --stage summary   Candidate list with final settings, validation metrics for all candidates.

Run with the PyTorch venv and torch's OpenMP for XGBoost:
  week 15/code/run_v3.sh 10_v3_validation.py --stage tune
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

from bench.data import homes, panel, static_matrix
from bench.engine import GRIDS, LINEAR, TREES, Prepared, baselines, fit_predict, tag
from common import ROOT, VAL, actuals, cohort_ids, dump, pooled, score

OUT = ROOT / 'week 15/visualizations/v3/validation'
PRED = OUT / 'predictions'
F0 = ('lags',)
FEATURE_SETS = {'F0 lags': F0, 'F0 + rolling stats': F0 + ('roll',), 'F0 + calendar': F0 + ('cal',),
                'F0 + frequency': F0 + ('freq',), 'F0 + residents/RN/LPN': F0 + ('ops',),
                'F0 + home characteristics': F0 + ('static',),
                'All sets': ('lags', 'roll', 'cal', 'freq', 'ops', 'static')}
REPS = ('Ridge', 'RF', 'XGBoost')


def key(model, scope, params, strategy, feats):
    return f'{model}__{scope}__{tag(params)}__{strategy}__{feats}'.replace(' ', '_').replace('/', '-')


def setup():
    ids = cohort_ids()
    S, _ = static_matrix(homes(ids))
    pan = panel(VAL['quarters'], ids)
    act, tg = actuals(pan, VAL['origins'])
    return ids, Prepared(pan, S), act, tg


def run(P, model, params, scope, feats, strategy, log):
    k = key(model, scope, params, strategy, feats)
    f = PRED / f'{k}.npz'
    if f.exists():
        return k, np.load(f)['pred'].astype(float)
    t0 = time.perf_counter()
    p = fit_predict(model, params, scope, FEATURE_SETS[feats], strategy, P, VAL['fit_end'], VAL['origins'])
    log[k] = round(time.perf_counter() - t0, 1)
    np.savez_compressed(f, pred=p.astype(np.float32))
    print(k, log[k], 's', flush=True)
    return k, p.astype(np.float32).astype(float)


def mean_mae(preds, act, tg, ids):
    fm, common = score(preds, act, tg, *VAL['targets'], ids)
    pm = pooled(fm).pivot(index='method', columns='horizon', values='MAE')
    pm['mean'] = pm.mean(1)
    return pm, fm, common


def stage_tune(P, act, tg, ids):
    log, preds, meta = {}, dict(baselines(P, VAL['origins'])), {}
    for model in LINEAR + TREES:
        for scope in ('local', 'pooled'):
            for params in GRIDS[model]:
                k, p = run(P, model, params, scope, 'F0 lags', 'recursive', log)
                preds[k], meta[k] = p, (model, scope, params)
    pm, fm, common = mean_mae(preds, act, tg, ids)
    assert (common.sum((0, 1)) == 676 * 86).all()
    chosen = {}
    for model in LINEAR + TREES:
        for scope in ('local', 'pooled'):
            ks = [k for k, m in meta.items() if m[0] == model and m[1] == scope]
            best = min(ks, key=lambda k: pm.loc[k, 'mean'])
            chosen[f'{model}|{scope}'] = {'model': model, 'scope': scope, 'params': meta[best][2],
                                          'mean_MAE': round(float(pm.loc[best, 'mean']), 4),
                                          'grid': {tag(meta[k][2]): round(float(pm.loc[k, 'mean']), 4) for k in ks}}
    pm.to_csv(OUT / 'tune_pooled_mae.csv')
    for b in ('Persistence', 'Seasonal naive', 'Moving average (7 days)'):
        np.savez_compressed(PRED / f'baseline__{b.replace(" ", "_")}.npz', pred=preds[b].astype(np.float32))
    dump(OUT / 'tuned.json', {'rule': 'lowest pooled validation MAE averaged over 1, 3, 7 days', 'chosen': chosen,
                              'runtime_seconds': log})


def stage_strategy(P, act, tg, ids):
    tuned = json.loads((OUT / 'tuned.json').read_text())['chosen']
    log, preds, choice = {}, {}, {}
    for c in tuned.values():
        for strat in ('recursive', 'direct'):
            k, preds[(c['model'], c['scope'], strat)] = run(P, c['model'], c['params'], c['scope'], 'F0 lags',
                                                            strat, log)
    named = {f'{m}|{s}|{st}': v for (m, s, st), v in preds.items()}
    pm, _, _ = mean_mae(named, act, tg, ids)
    for c in tuned.values():
        r, d = (pm.loc[f'{c["model"]}|{c["scope"]}|{s}', [3, 7]].mean() for s in ('recursive', 'direct'))
        choice[f'{c["model"]}|{c["scope"]}'] = {'strategy': 'direct' if d < r else 'recursive',
                                                'mean_MAE_3_7': {'recursive': round(r, 4), 'direct': round(d, 4)}}
    pm.to_csv(OUT / 'strategy_pooled_mae.csv')
    dump(OUT / 'strategy.json', {'rule': 'lower pooled validation MAE averaged over 3 and 7 days', 'choice': choice,
                                 'runtime_seconds': log})


def stage_features(P, act, tg, ids):
    tuned = json.loads((OUT / 'tuned.json').read_text())['chosen']
    strat = json.loads((OUT / 'strategy.json').read_text())['choice']
    log, preds = {}, {}
    for model in REPS:
        c, st = tuned[f'{model}|pooled'], strat[f'{model}|pooled']['strategy']
        for fs in FEATURE_SETS:
            _, preds[f'{model}|pooled|{fs}'] = run(P, model, c['params'], 'pooled', fs, st, log)
        for fs in ('F0 lags', 'All sets'):
            _, preds[f'{model}|pooled-home|{fs}'] = run(P, model, c['params'], 'pooled-home', fs, st, log)
    pm, fm, _ = mean_mae(preds, act, tg, ids)
    pm.to_csv(OUT / 'features_pooled_mae.csv')
    # Feature set kept per family: linear from Ridge, trees from the mean of RF and XGBoost.
    sets = list(FEATURE_SETS)
    lin = {fs: float(pm.loc[f'Ridge|pooled|{fs}', 'mean']) for fs in sets}
    tre = {fs: float(np.mean([pm.loc[f'{m}|pooled|{fs}', 'mean'] for m in ('RF', 'XGBoost')])) for fs in sets}
    choice = {'linear': min(lin, key=lin.get), 'trees': min(tre, key=tre.get),
              'scores': {'linear (Ridge)': lin, 'trees (mean of RF, XGBoost)': tre}}
    choice['importance'] = block_importance(P, tuned['XGBoost|pooled']['params'])
    dump(OUT / 'features.json', {'rule': 'lowest pooled validation MAE averaged over 1, 3, 7 days',
                                 **choice, 'runtime_seconds': log})
    print(json.dumps({k: v for k, v in choice.items() if k != 'scores'}, indent=1, default=str))


def block_importance(P, params):
    """Permutation importance by feature block: pooled XGBoost (1 day ahead) fitted on Jan-Jun 2025,
    scored on Jul-Sep 2025 rows (inside the fit period; validation is not used)."""
    from bench import engine as E
    blocks = FEATURE_SETS['All sets']
    fit_last = P.idx('2025-06-30')
    hold_last = P.idx(VAL['fit_end'])
    srcs = E.sources_for(blocks)
    sc = P.scalers(fit_last, srcs)
    Xtr, ytr, Xho, yho = [], [], [], []
    for j in range(P.n):
        mu = {s: E._mu_sd(sc, s, 'pooled', j) for s in srcs}
        ser = {s: (P.Y[s][:, j] - mu[s][0]) / mu[s][1] for s in srcs}
        X, y = E._rows(P, ser, j, hold_last, 1, blocks, srcs)
        n_tr = len(E._rows(P, ser, j, fit_last, 1, blocks, srcs)[1])
        Xtr.append(X[:n_tr]); ytr.append(y[:n_tr]); Xho.append(X[n_tr:]); yho.append(y[n_tr:])
    Xtr, ytr, Xho, yho = map(np.concatenate, (Xtr, ytr, Xho, yho))
    m = E.new_model('XGBoost', params, -1).fit(Xtr, ytr)
    base = np.abs(m.predict(Xho) - yho).mean()
    sizes = {'lags': 14, 'roll': 7, 'cal': 6, 'freq': 4, 'ops': 42, 'static': P.static.shape[1]}
    rng, out, start = np.random.default_rng(17), {}, 0
    for b in blocks:
        cols = slice(start, start + sizes[b]); start += sizes[b]
        inc = []
        for _ in range(3):
            Xp = Xho.copy()
            Xp[:, cols] = Xp[rng.permutation(len(Xp))][:, cols]
            inc.append(np.abs(m.predict(Xp) - yho).mean() - base)
        out[b] = round(float(np.mean(inc)), 5)
    assert start == Xho.shape[1]
    return {'scaled_MAE_increase_when_block_shuffled': out, 'baseline_scaled_MAE': round(float(base), 5)}


def stage_ts(P, act, tg, ids):
    from bench.ts import fit_predict_ts
    log = {}
    for kind in ('ARIMA', 'SARIMA', 'ETS'):
        f = PRED / f'ts__{kind}.npz'
        if f.exists():
            continue
        t0 = time.perf_counter()
        p = fit_predict_ts(kind, P, VAL['fit_end'], VAL['origins'])
        log[kind] = round(time.perf_counter() - t0, 1)
        np.savez_compressed(f, pred=p.astype(np.float32))
        print(kind, log[kind], 's', 'missing share', float(np.isnan(p).mean()), flush=True)
    dump(OUT / 'ts_runtime.json', log)


def stage_nn(P, act, tg, ids):
    from neural import fit_predict_neural
    pan = {s: pd.DataFrame(P.Y[s], index=P.dates, columns=ids) for s in P.Y}
    old = ROOT / 'week 15/visualizations/validation/predictions'
    log = {}
    for fam in ('MLP', 'LSTM', 'GRU', 'CNN', 'Transformer'):
        for scope, old_scope in (('local', 'Local'), ('pooled', 'Global_shared_scaling')):
            f = PRED / f'nn__{fam}__{scope}.npz'
            if f.exists():
                continue
            src = old / f'{fam}_{old_scope}_rec_cna.npz'
            if src.exists():  # identical setup in Week 15
                np.savez_compressed(f, pred=np.load(src)['pred'])
                print('reused', fam, scope, flush=True)
                continue
            t0 = time.perf_counter()
            mean, _ = fit_predict_neural(fam, 'Local' if scope == 'local' else 'Global shared scaling', pan,
                                         VAL['fit_end'], VAL['origins'])
            log[f'{fam}|{scope}'] = round(time.perf_counter() - t0, 1)
            np.savez_compressed(f, pred=mean.astype(np.float32))
            print(fam, scope, log[f'{fam}|{scope}'], 's', flush=True)
    dump(OUT / 'nn_runtime.json', log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['tune', 'strategy', 'features', 'ts', 'nn'])
    a = ap.parse_args()
    PRED.mkdir(parents=True, exist_ok=True)
    ids, P, act, tg = setup()
    {'tune': stage_tune, 'strategy': stage_strategy, 'features': stage_features, 'ts': stage_ts,
     'nn': stage_nn}[a.stage](P, act, tg, ids)


if __name__ == '__main__':
    main()
