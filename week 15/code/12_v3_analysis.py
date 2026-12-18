"""Benchmark v3 analysis: metrics, rankings and recommendations (reads 11_v3_final.py outputs).

Periods: P1 = targets Jan 7 - Mar 31, 2026; P2 = targets Apr 7 - Jun 30, 2026.
Pairs: a (home, target date, horizon) is scored only if every candidate has a forecast and the
actual is valid, so all candidates are compared on identical pairs within a period.
Point metrics: MAE, RMSE, ME (forecast - actual), MAPE (actual > 1), sMAPE, MASE (scaled by each
home's 2025 seasonal-naive MAE, mean |y_t - y_(t-7)|).
Intervals (P2 only): split conformal from P1 absolute errors (per home, horizon, candidate);
coverage, mean width, normalized width (width / mean actual), Winkler interval score.
Ranking: per-home MAE ranks across candidates; mean rank; Friedman test; Nemenyi critical difference.
Recommendations: per group (size, ownership, quality, region, urban/rural) and task
(1-day MAE, 7-day MAE, 90% Winkler score at 1 and 7 days), top three candidates.

Run: week 15/code/run_v3.sh 12_v3_analysis.py
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, studentized_range

from bench.data import GROUP_ORDER, homes, panel
from common import ROOT, actuals, cohort_ids, dump

FINAL = ROOT / 'week 15/visualizations/v3/final'
OUT = ROOT / 'week 15/visualizations/v3/analysis'
FIG = ROOT / 'week 15/visualizations/figures'
HORIZONS = (1, 3, 7)
PERIODS = {'P1': ('2026-01-07', '2026-03-31'), 'P2': ('2026-04-07', '2026-06-30')}
LEVELS = (0.8, 0.9, 0.95)
MIN_RES = 60
INK, INK2, GRID, SURFACE = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
FAM_COLOR = {'Baseline': '#52514e', 'Statistical': '#e87ba4', 'Linear': '#2a78d6', 'Tree/ensemble': '#eb6834',
             'Neural network': '#1baf7a', 'Foundation model': '#6250d6'}


def load():
    lock = json.loads((FINAL / 'lock_v3.json').read_text())
    cands = dict(lock['candidates'])
    add = FINAL / 'lock_v3_addendum.json'
    if add.exists():  # zero-shot foundation model added after lock_v3 (no validation choices)
        a = json.loads(add.read_text())
        cands[a['candidate']] = {'kind': 'fm', 'family': a['family'], 'scope': a['scope']}
    preds = {}
    for f in sorted((FINAL / 'forecasts').glob('*.npz')):
        z = np.load(f)
        preds[str(z['name'])] = z['pred'].astype(float)
    assert set(preds) == set(cands), set(cands) ^ set(preds)
    return lock, cands, preds


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lock, cands, preds = load()
    names = list(cands)
    ids = cohort_ids()
    h = homes(ids)
    pan = panel(('2025q1', '2025q2', '2025q3', '2025q4', '2026q1', '2026q2'), ids)
    origins = pd.date_range(*lock['origins'])
    act, tg = actuals(pan, origins)
    y25 = pan['cna'].loc[:'2025-12-31'].to_numpy()
    scale = np.nanmean(np.abs(y25[7:] - y25[:-7]), 0)  # per-home seasonal-naive MAE in 2025
    P = np.stack([preds[n] for n in names])  # [cand, home, origin, h]
    finite_all = np.isfinite(P).all(0) & np.isfinite(act)

    rows, masks = [], {}
    for per, (a, b) in PERIODS.items():
        m = finite_all & (tg >= np.datetime64(a)) & (tg <= np.datetime64(b))
        masks[per] = m
        for ci, n in enumerate(names):
            e = P[ci] - act
            for k, hz in enumerate(HORIZONS):
                mk = m[:, :, k]
                ee, yy, pp = e[:, :, k], act[:, :, k], P[ci][:, :, k]
                cnt = mk.sum(1)
                ae = np.where(mk, np.abs(ee), 0)
                rows.append(pd.DataFrame({
                    'period': per, 'candidate': n, 'horizon': hz, 'PROVNUM': ids, 'n': cnt,
                    'mae': ae.sum(1) / np.maximum(cnt, 1),
                    'mse': np.where(mk, ee ** 2, 0).sum(1) / np.maximum(cnt, 1),
                    'me': np.where(mk, ee, 0).sum(1) / np.maximum(cnt, 1),
                    'ape_sum': np.where(mk & (yy > 1), np.abs(ee) / np.where(yy > 1, yy, 1), 0).sum(1),
                    'ape_n': (mk & (yy > 1)).sum(1),
                    'sape': np.where(mk, 2 * np.abs(ee) / np.maximum(np.abs(yy) + np.abs(pp), 1e-9), 0).sum(1)
                           / np.maximum(cnt, 1),
                    'mase': ae.sum(1) / np.maximum(cnt, 1) / scale}))
    fm = pd.concat(rows, ignore_index=True)
    fm = fm[fm.n > 0]
    fm.to_csv(OUT / 'metrics_by_home.csv.gz', index=False)

    def pool(df):
        w = df.n
        return pd.Series({'homes': df.PROVNUM.nunique(), 'pairs': int(w.sum()),
                          'MAE': (df.mae * w).sum() / w.sum(), 'RMSE': np.sqrt((df.mse * w).sum() / w.sum()),
                          'ME': (df.me * w).sum() / w.sum(), 'MAPE %': 100 * df.ape_sum.sum() / df.ape_n.sum(),
                          'sMAPE %': 100 * (df.sape * w).sum() / w.sum(), 'MASE': (df.mase * w).sum() / w.sum()})
    point = fm.groupby(['period', 'candidate', 'horizon']).apply(pool, include_groups=False).reset_index()
    point['family'] = point.candidate.map(lambda n: cands[n]['family'])
    point.to_csv(OUT / 'point_metrics.csv', index=False)

    # Intervals: P1 errors -> half-widths; scored on P2.
    m1, m2 = masks['P1'], masks['P2']
    irows = []
    for ci, n in enumerate(names):
        absr = np.where(m1, np.abs(P[ci] - act), np.nan)
        nres = np.isfinite(absr).sum(1)  # [home, h]
        srt = np.sort(np.where(np.isfinite(absr), absr, np.inf), axis=1)
        for lv in LEVELS:
            k = np.ceil((nres + 1) * lv).astype(int)
            q = np.take_along_axis(srt, np.clip(k - 1, 0, srt.shape[1] - 1)[:, None, :], 1)[:, 0, :]
            q = np.where((nres >= MIN_RES) & (k <= nres), q, np.nan)
            lo, hi = np.maximum(P[ci] - q[:, None, :], 0), P[ci] + q[:, None, :]
            a = 1 - lv
            ws = (hi - lo) + (2 / a) * (lo - act) * (act < lo) + (2 / a) * (act - hi) * (act > hi)
            mm = m2 & np.isfinite(q)[:, None, :]
            for kk, hz in enumerate(HORIZONS):
                mk = mm[:, :, kk]
                cnt = mk.sum(1)
                inside = ((act >= lo) & (act <= hi))[:, :, kk]
                irows.append(pd.DataFrame({
                    'candidate': n, 'level': lv, 'horizon': hz, 'PROVNUM': ids, 'n': cnt,
                    'coverage': np.where(mk, inside, 0).sum(1) / np.maximum(cnt, 1),
                    'width': np.where(mk, (hi - lo)[:, :, kk], 0).sum(1) / np.maximum(cnt, 1),
                    'winkler': np.where(mk, ws[:, :, kk], 0).sum(1) / np.maximum(cnt, 1),
                    'mean_actual': np.where(mk, act[:, :, kk], 0).sum(1) / np.maximum(cnt, 1)}))
    iv = pd.concat(irows, ignore_index=True)
    iv = iv[iv.n > 0]
    iv.to_csv(OUT / 'intervals_by_home.csv.gz', index=False)

    def ipool(df):
        w = df.n
        return pd.Series({'homes': df.PROVNUM.nunique(), 'coverage %': 100 * (df.coverage * w).sum() / w.sum(),
                          'width': (df.width * w).sum() / w.sum(),
                          'normalized width %': 100 * (df.width * w).sum() / (df.mean_actual * w).sum(),
                          'Winkler': (df.winkler * w).sum() / w.sum(),
                          'homes >10 pts under': int((df.coverage < df.name[1] - 0.10).sum())})
    ipt = iv.groupby(['candidate', 'level', 'horizon']).apply(ipool, include_groups=False).reset_index()
    ipt['family'] = ipt.candidate.map(lambda n: cands[n]['family'])
    ipt.to_csv(OUT / 'interval_metrics.csv', index=False)

    # Rankings with Friedman / Nemenyi on per-home MAE.
    rank_rows, cd_info = [], {}
    for per in PERIODS:
        for hz in HORIZONS:
            w = fm[(fm.period == per) & (fm.horizon == hz)].pivot(index='PROVNUM', columns='candidate',
                                                                     values='mae').dropna()
            r = w.rank(axis=1)
            k_, n_ = w.shape[1], w.shape[0]
            stat = friedmanchisquare(*[w[c] for c in w.columns])
            cd = studentized_range.ppf(0.95, k_, np.inf) / np.sqrt(2) * np.sqrt(k_ * (k_ + 1) / (6 * n_))
            cd_info[f'{per} H{hz}'] = {'homes': n_, 'candidates': k_, 'friedman_p': float(stat.pvalue),
                                       'nemenyi_CD': float(cd)}
            mr = r.mean().rename('mean_rank').reset_index()
            mr['period'], mr['horizon'] = per, hz
            mr['win_share %'] = mr.candidate.map((w.idxmin(axis=1).value_counts() / n_ * 100).to_dict()).fillna(0)
            rank_rows.append(mr)
    ranks = pd.concat(rank_rows, ignore_index=True)
    ranks['family'] = ranks.candidate.map(lambda n: cands[n]['family'])
    ranks.to_csv(OUT / 'ranks.csv', index=False)

    # Recommendations by group and task (P2 point; P2 intervals at 90%).
    d = fm[fm.period == 'P2'].merge(h, left_on='PROVNUM', right_index=True)
    di = iv[iv.level == 0.9].merge(h, left_on='PROVNUM', right_index=True)
    recs = []
    for col, order in GROUP_ORDER.items():
        for g in order:
            for task, src, hz, metric in (('1-day point (MAE)', d, 1, 'mae'), ('7-day point (MAE)', d, 7, 'mae'),
                                          ('1-day 90% interval (Winkler)', di, 1, 'winkler'),
                                          ('7-day 90% interval (Winkler)', di, 7, 'winkler')):
                s = src[(src[col] == g) & (src.horizon == hz)]
                if s.empty:
                    continue
                sc = s.assign(wm=s[metric] * s.n).groupby('candidate')[['wm', 'n']].sum()
                sc = (sc.wm / sc.n).sort_values()
                top = sc.index[:3].tolist()
                recs.append({'grouping': col, 'group': g, 'homes': s.PROVNUM.nunique(), 'task': task,
                             'best': top[0], 'second': top[1], 'third': top[2], 'best value': sc.iloc[0],
                             'gap 2nd': sc.iloc[1] - sc.iloc[0], 'gap 3rd': sc.iloc[2] - sc.iloc[0],
                             'best family': cands[top[0]]['family'],
                             'local best': next((c for c in sc.index if cands[c].get('scope') == 'local'), None)})
    rec = pd.DataFrame(recs)
    rec.to_csv(OUT / 'recommendations.csv', index=False)

    # Figure: mean rank (P2, 1 and 7 days) with the Nemenyi critical difference.
    fig, axes = plt.subplots(1, 2, figsize=(11, 8.2), sharey=False, facecolor=SURFACE)
    for ax, hz in zip(axes, (1, 7)):
        ax.set_facecolor(SURFACE)
        r = ranks[(ranks.period == 'P2') & (ranks.horizon == hz)].sort_values('mean_rank')
        yv = np.arange(len(r))[::-1]
        ax.scatter(r.mean_rank, yv, s=36, c=[FAM_COLOR[f] for f in r.family], zorder=3, edgecolor=SURFACE)
        ax.set_yticks(yv)
        ax.set_yticklabels(r.candidate.str.replace(' | ', ', '), fontsize=7.5, color=INK)
        cd = cd_info[f'P2 H{hz}']['nemenyi_CD']
        best = r.mean_rank.min()
        ax.axvspan(best, best + cd, color='#eef3fb', zorder=0)
        ax.set_xlabel('Mean rank of per-home MAE (lower is better)', fontsize=9, color=INK2)
        ax.set_title(f'{hz} day{"s" * (hz > 1)} ahead', loc='left', fontsize=10.5, color=INK)
        ax.grid(axis='x', color=GRID, lw=0.8, zorder=0)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color(GRID)
        ax.tick_params(axis='x', colors=INK2, labelsize=8.5)
    handles = [plt.Line2D([], [], marker='o', ls='', color=c, label=f) for f, c in FAM_COLOR.items()]
    fig.legend(handles=handles, loc='upper left', ncol=6, frameon=False, fontsize=8.5, bbox_to_anchor=(0.003, 0.925))
    fig.suptitle('Apr–Jun 2026: ranking of all models', x=0.01, ha='left', fontsize=12, color=INK)
    fig.text(0.01, 0.935, 'Shaded band: models whose mean rank is within the Nemenyi critical difference of the best '
             '(not significantly different at 5%).', fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.885))
    fig.savefig(FIG / 'v3_01_rank_all_models.png', dpi=200, facecolor=SURFACE)
    plt.close(fig)

    summary = {'candidates': len(names), 'scored_pairs': {per: masks[per].sum((0, 1)).tolist() for per in PERIODS},
               'friedman_nemenyi': cd_info}
    dump(OUT / 'summary.json', summary)
    print(json.dumps(summary, indent=1))
    for per in PERIODS:
        t = point[point.period == per].pivot(index='candidate', columns='horizon', values='MAE').sort_values(1)
        print(per); print(t.round(2).head(12).to_string())


if __name__ == '__main__':
    main()
