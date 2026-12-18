"""Figure and short summary for the Q4 2025 validation benchmark (reads 04's outputs).

Run from the project root after 04:
    python3 "week 14/code/05_validation_report.py"
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SIZES = ['<=100 beds', '101-120 beds', '>120 beds']
SIZE_LABEL = {'<=100 beds': '≤100 beds', '101-120 beds': '101–120 beds', '>120 beds': '>120 beds'}
HORIZON_COLOR = {1: '#86b6ef', 3: '#2a78d6', 7: '#104281'}  # one-hue ramp: ordered horizons
INK, INK2, GRID, SURFACE = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
# Reader-facing names. "Raw scale" in the data files means one statewide mean/SD
# (shared scaling); "per-facility normalized" means each home's own mean/SD.
SCOPE_LABEL = {'Global (raw scale)': 'all homes, shared scaling',
               'Global (per-facility normalized)': 'all homes, scaling within each home'}
FAMILY_LABEL = {'Ridge': 'Ridge', 'RF': 'Random forest'}


def markdown(df):
    cells = [list(map(str, df.columns))] + df.astype(str).values.tolist()
    lines = ['| ' + ' | '.join(r) + ' |' for r in cells]
    return '\n'.join([lines[0], '| ' + ' | '.join('---' for _ in df.columns) + ' |', *lines[1:]])


def figure(gains, counts, path):
    fam = ['Ridge', 'RF']
    scopes = ['Global (raw scale)', 'Global (per-facility normalized)']
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), sharey=True, facecolor=SURFACE)
    width, gap = 0.24, 0.03
    for r, f in enumerate(fam):
        for c, s in enumerate(scopes):
            ax = axes[r, c]
            ax.set_facecolor(SURFACE)
            g = gains[(gains.family == f) & (gains.global_scope == s)]
            for k, h in enumerate((1, 3, 7)):
                stats = g[g.horizon == h].groupby('size_group').gain.agg(['mean', 'std', 'size']).reindex(SIZES)
                x = np.arange(len(SIZES)) + (k - 1) * (width + gap)
                ci = 1.96 * stats['std'] / np.sqrt(stats['size'])
                ax.bar(x, stats['mean'], width, color=HORIZON_COLOR[h], label=f'{h} day{"s" * (h > 1)} ahead',
                       zorder=2)
                ax.errorbar(x, stats['mean'], yerr=ci, fmt='none', ecolor=INK2, elinewidth=1, capsize=2, zorder=3)
            ax.axhline(0, color=INK2, lw=1, zorder=1)
            ax.grid(axis='y', color=GRID, lw=0.8, zorder=0)
            ax.set_xticks(range(len(SIZES)))
            ax.set_xticklabels([f'{SIZE_LABEL[s_]}\n(n={counts[s_]})' for s_ in SIZES], color=INK2, fontsize=9)
            ax.tick_params(axis='y', colors=INK2, labelsize=9)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
            for side in ('left', 'bottom'):
                ax.spines[side].set_color(GRID)
            ax.set_title(f'{FAMILY_LABEL[f]}, {SCOPE_LABEL[s].removeprefix("all homes, ")}', fontsize=10.5,
                         color=INK, loc='left')
            if c == 0:
                ax.set_ylabel('Gain in average miss\n(CNA min per resident-day)', fontsize=9, color=INK2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper left', ncol=3, frameon=False, fontsize=9,
               bbox_to_anchor=(0.003, 0.905))
    fig.suptitle('Oct–Dec 2025 validation: gain from training on all homes, by home size', x=0.01, ha='left',
                 fontsize=12, color=INK, y=0.995)
    fig.text(0.01, 0.945, 'Bar: average over homes of (one-home MAE − all-homes MAE). Above 0 means training on '
             'all homes gave a smaller average miss.', fontsize=8.5, color=INK2)
    fig.text(0.01, 0.915, 'Whiskers: approximate 95% interval for that average, assuming homes are independent. '
             'They are not forecast ranges.', fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='.')
    a = ap.parse_args()
    root = Path(a.root).resolve()
    d = root / 'week 14/visualizations/benchmark_validation'
    fig_dir = root / 'week 14/visualizations/figures'
    fig_dir.mkdir(parents=True, exist_ok=True)
    gains = pd.read_csv(d / 'local_global_gain_by_facility.csv', dtype={'PROVNUM': str})
    summary = pd.read_csv(d / 'validation_summary.csv', index_col=0)
    gsum = pd.read_csv(d / 'local_global_gain_summary.csv')
    protocol = json.loads((d / 'protocol.json').read_text())
    counts = gains.drop_duplicates('PROVNUM').size_group.value_counts().to_dict()
    figure(gains, counts, fig_dir / '01_local_global_gain_by_size.png')

    mae = summary[['MAE H1', 'MAE H3', 'MAE H7']].round(2).reset_index()
    mae['method'] = mae.method.str.replace(' | ', ' · ', regex=False)  # '|' would break the table
    gsum = gsum.copy()
    gsum['size_group'] = gsum.size_group.map(lambda s: SIZE_LABEL.get(s, s))
    gsum['better / tie / worse'] = (gsum.global_better.astype(int).astype(str) + ' / ' +
                                    gsum.near_tie.astype(int).astype(str) + ' / ' +
                                    gsum.global_worse.astype(int).astype(str))
    gview = gsum[['family', 'global_scope', 'horizon', 'size_group', 'facilities', 'mean_gain',
                  'median_gain', 'better / tie / worse']].copy()
    gview['facilities'] = gview.facilities.astype(int)
    gview[['mean_gain', 'median_gain']] = gview[['mean_gain', 'median_gain']].round(2)
    size_order = {'All': 0, **{SIZE_LABEL[s]: i + 1 for i, s in enumerate(SIZES)}}
    gview = (gview.assign(_s=gview.size_group.map(size_order))
                  .sort_values(['family', 'global_scope', '_s', 'horizon']).drop(columns='_s'))
    rt = pd.DataFrame([(k.replace(' | ', ' · '), f'{v:.1f}' if v >= 0.1 else '<0.1') for k, v in protocol['runtime_seconds'].items()],
                      columns=['configuration', 'fit + predict seconds'])
    md = ['# Q4 2025 validation benchmark (first statewide run)', '',
          f'{protocol["facilities"]} facilities (cohort with complete 2025 data). Fit on target days '
          f'{protocol["fit_target_days"][0]} to {protocol["fit_target_days"][1]} with a 14-day window; '
          f'daily origins {protocol["origins"][0]} to {protocol["origins"][1]}; recursive H3/H7. '
          f'All methods scored on the same {protocol["target_days"]} target dates '
          f'({protocol["common_targets"][0]} to {protocol["common_targets"][1]}), '
          f'{protocol["pairs_per_horizon"]:,} facility-date pairs per horizon. No 2026 data were read. '
          'Settings are fixed defaults, not tuned. Q4 is validation, not the final test.', '',
          '## MAE (CNA minutes per resident-day)', '', markdown(mae), '',
          'Seasonal naive predicts y(target − 7) at every horizon, so its error is identical across horizons; '
          'persistence at H7 equals seasonal naive for the same reason.', '',
          '![Local-Global gain by size](../figures/01_local_global_gain_by_size.png)', '',
          '## Local − Global gain', '',
          f'Gain = Local MAE − Global MAE per facility; better / worse use a ±{protocol["tie_threshold"]} '
          'minute descriptive threshold.', '', markdown(gview), '',
          '## Runtime (8 CPU cores, n_jobs=-1)', '', markdown(rt)]
    (d / 'validation_benchmark_summary.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
