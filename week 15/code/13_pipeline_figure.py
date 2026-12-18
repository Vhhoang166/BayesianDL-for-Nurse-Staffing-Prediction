"""Figure 1 for the paper: the end-to-end forecasting pipeline (benchmark v3)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from common import ROOT

INK, INK2, SURFACE = '#0b0b0b', '#52514e', '#fcfcfb'
STAGE = {'data': '#eef3fb', 'model': '#fdf0ea', 'eval': '#eaf7f1'}
EDGE = {'data': '#2a78d6', 'model': '#eb6834', 'eval': '#1baf7a'}

BOXES = [  # (row, col, kind, title, lines)
    (0, 0, 'data', '1. Data', ['CMS PBJ daily staffing', 'Provider Information', 'USDA rural–urban codes']),
    (0, 1, 'data', '2. Screening & cohort', ['valid-day rules', 'complete 2025 history', '676 Florida homes']),
    (0, 2, 'data', '3. Features', ['lags · rolling stats', 'calendar · frequency', 'other staff · home profile',
                                   'AI-drafted pool + screening']),
    (0, 3, 'model', '4. Data strategy', ['local (one model per home)', 'pooled, shared scaling',
                                         'pooled, per-home scaling']),
    (1, 3, 'model', '5. Model families', ['baselines · ARIMA/SARIMA/ETS', 'OLS · Ridge · Lasso · Elastic Net',
                                          'CART · bagging · RF · extra trees', 'gradient boosting · XGBoost', 'MLP, LSTM, GRU, CNN, Transformer']),
    (1, 2, 'model', '6. Multi-step & tuning', ['recursive vs direct', 'small grids, 3 seeds',
                                               'chosen on validation only']),
    (1, 1, 'eval', '7. Lock, refit, intervals', ['settings saved with checksums', 'refit on all of 2025',
                                                 'split-conformal intervals']),
    (1, 0, 'eval', '8. Evaluate & guide', ['MAE · RMSE · MAPE · MASE', 'coverage · width · Winkler',
                                                'ranks by home type & task']),
]


def main():
    fig, ax = plt.subplots(figsize=(11, 4.6), facecolor=SURFACE)
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 2)
    ax.axis('off')
    W, H = 0.9, 0.78
    pos = {}
    for row, col, kind, title, lines in BOXES:
        x, y = col + 0.04, 1.11 - row * 1.0
        pos[(row, col)] = (x, y)
        ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle='round,pad=0.01,rounding_size=0.04',
                                    fc=STAGE[kind], ec=EDGE[kind], lw=1.4))
        ax.text(x + 0.04, y + H - 0.09, title, fontsize=9, weight='bold', color=INK, va='top')
        for i, t in enumerate(lines):
            ax.text(x + 0.04, y + H - 0.24 - i * 0.105, t, fontsize=7.1, color=INK2, va='top')
    arrow = dict(arrowstyle='-|>', color=INK2, lw=1.2, mutation_scale=11)
    for c in range(3):  # top row, left to right
        x, y = pos[(0, c)]
        ax.annotate('', xy=(x + 1.0, y + H / 2), xytext=(x + W, y + H / 2), arrowprops=arrow)
    x, y = pos[(0, 3)]
    ax.annotate('', xy=(x + W / 2, y - 0.22 + 0.0), xytext=(x + W / 2, y), arrowprops=arrow)
    for c in (3, 2, 1):  # bottom row, right to left
        x, y = pos[(1, c)]
        ax.annotate('', xy=(x - 0.1, y + H / 2), xytext=(x, y + H / 2), arrowprops=arrow)
    fig.savefig(ROOT / 'week 15/visualizations/figures/v3_00_pipeline.png', dpi=220, facecolor=SURFACE,
                bbox_inches='tight')


if __name__ == '__main__':
    main()
