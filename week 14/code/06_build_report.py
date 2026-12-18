"""Make the forecast-example figure and build the Week 14 report (HTML + PDF).

The report text is written by hand in week 14/documents/week14_report.md.
This script turns it into a standalone HTML page (figures embedded) and,
if Google Chrome is available, a PDF.

Run from the project root after 01-05:
    python3 "week 14/code/06_build_report.py"
"""
import argparse
import base64
import html
import re
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

INK, INK2, GRID, SURFACE = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
LOCAL, GLOBAL = '#eb6834', '#2a78d6'  # categorical slots 2 and 1
CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
ORIGIN = pd.Timestamp('2025-11-10')


def example_figure(root, path):
    d = root / 'week 14/visualizations'
    cohort = pd.read_csv(d / 'cohort/cohort_2025.csv', dtype={'PROVNUM': str})
    gains = pd.read_csv(d / 'benchmark_validation/local_global_gain_by_facility.csv', dtype={'PROVNUM': str})
    # Rule fixed before looking at the plot: a 120-bed facility whose RF raw-scale
    # H1 gain is closest to the statewide median gain (a typical case, not a best case).
    g = gains[(gains.family == 'RF') & (gains.global_scope == 'Global (raw scale)') & (gains.horizon == 1)]
    beds120 = set(cohort.loc[cohort.certified_beds.eq(120) & cohort.in_cohort, 'PROVNUM'])
    g = g[g.PROVNUM.isin(beds120)]
    fid = g.iloc[(g.gain - gains.loc[(gains.family == 'RF') & (gains.global_scope == 'Global (raw scale)')
                                     & (gains.horizon == 1), 'gain'].median()).abs().argsort()].PROVNUM.iloc[0]

    frames = [pd.read_csv(root / f'dataset/pbj_fl_2025q{q}.csv', dtype=str,
                          usecols=['PROVNUM', 'WorkDate', 'MDScensus', 'Hrs_CNA']) for q in (3, 4)]
    s = pd.concat(frames)
    s = s[s.PROVNUM == fid]
    s['date'] = pd.to_datetime(s.WorkDate, format='%Y%m%d')
    s = s.set_index('date').sort_index()
    y = 60 * s.Hrs_CNA.astype(float) / s.MDScensus.astype(float)
    pr = pd.read_csv(d / 'benchmark_validation/validation_predictions.csv.gz', dtype={'PROVNUM': str},
                     parse_dates=['origin', 'target'])
    pr = pr[(pr.PROVNUM == fid) & (pr.origin == ORIGIN)]

    fig, ax = plt.subplots(figsize=(9.5, 4.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    start, end = ORIGIN - pd.Timedelta(days=20), ORIGIN + pd.Timedelta(days=7)
    win0 = ORIGIN - pd.Timedelta(days=13)
    ax.axvspan(win0 - pd.Timedelta(hours=12), ORIGIN + pd.Timedelta(hours=12), color='#eef3fb', zorder=0)
    yy = y[start:end]
    ax.plot(yy.index, yy.values, color=INK, lw=2, marker='o', ms=4, zorder=2, label='Actual')
    ax.axvline(ORIGIN, color=INK2, lw=1, ls='--', zorder=1)
    for method, color, name, dx in [('RF | Local', LOCAL, 'Random forest, trained on this home', -5),
                                    ('RF | Global (raw scale)', GLOBAL, 'Random forest, trained on all homes', 5)]:
        p = pr[pr.method == method].sort_values('horizon')
        ax.scatter(p.target + pd.Timedelta(hours=dx), p.prediction, s=70, color=color, edgecolor=SURFACE,
                   linewidth=2, zorder=4, label=name)
    lo, hi = ax.get_ylim()
    for h in (1, 3, 7):
        t = ORIGIN + pd.Timedelta(days=h)
        ax.text(t, hi, f'+{h} day{"s" * (h > 1)}', ha='center', va='bottom', fontsize=9, color=INK2)
    ax.text(win0 + (ORIGIN - win0) / 2, lo + 0.02 * (hi - lo), 'Input: last 14 days', ha='center',
            va='bottom', fontsize=9, color=INK2)
    ax.text(ORIGIN, lo + 0.02 * (hi - lo), '  Forecast made\n  here (Nov 10)', ha='left', va='bottom',
            fontsize=9, color=INK2)
    ax.set_ylim(lo, hi)
    ax.grid(axis='y', color=GRID, lw=0.8, zorder=0)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.set_ylabel('CNA minutes per resident-day', fontsize=9, color=INK2)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%b %d'))
    ax.legend(frameon=False, fontsize=9, loc='upper left', bbox_to_anchor=(0, -0.1), ncol=3)
    ax.set_title(f'One forecast, step by step (facility {fid}, 120 beds)', loc='left', fontsize=11.5,
                 color=INK, pad=18)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return fid


def inline(text):
    text = html.escape(text, quote=False)
    text = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', text)
    text = re.sub(r'(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])', r'<em>\1</em>', text)
    return re.sub(r'`(.+?)`', r'<code>\1</code>', text)


def to_html(md, base):
    out, para, i = [], [], 0
    lines = md.splitlines()

    def flush():
        if para:
            out.append('<p>' + inline(' '.join(para)) + '</p>')
            para.clear()
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            flush(); i += 1; continue
        if line.startswith('#'):
            flush()
            level = len(line) - len(line.lstrip('#'))
            out.append(f'<h{level}>{inline(line[level:].strip())}</h{level}>')
        elif line.startswith('!['):
            flush()
            alt, src = re.match(r'!\[(.*?)\]\((.*?)\)', line).groups()
            data = base64.b64encode((base / src).read_bytes()).decode()
            out.append(f'<figure><img alt="{html.escape(alt)}" src="data:image/png;base64,{data}"></figure>')
        elif line.startswith('|'):
            flush()
            rows = []
            while i < len(lines) and lines[i].startswith('|'):
                rows.append([c.strip() for c in lines[i].strip().strip('|').split('|')]); i += 1
            head, body = rows[0], rows[2:]
            out.append('<table><thead><tr>' + ''.join(f'<th>{inline(c)}</th>' for c in head) + '</tr></thead><tbody>'
                       + ''.join('<tr>' + ''.join(f'<td>{inline(c)}</td>' for c in r) + '</tr>' for r in body)
                       + '</tbody></table>')
            continue
        elif re.match(r'^(- |\d+\. )', line):
            flush()
            tag = 'ol' if line[0].isdigit() else 'ul'
            items = []
            while i < len(lines) and re.match(r'^(- |\d+\. )', lines[i]):
                items.append(re.sub(r'^(- |\d+\. )', '', lines[i])); i += 1
            out.append(f'<{tag}>' + ''.join(f'<li>{inline(t)}</li>' for t in items) + f'</{tag}>')
            continue
        elif line.startswith('> '):
            flush()
            out.append(f'<aside>{inline(line[2:])}</aside>')
        else:
            para.append(line.strip())
        i += 1
    flush()
    return '\n'.join(out)


CSS = """
:root{--ink:#0b0b0b;--ink2:#52514e;--line:#e4e3df;--bg:#fcfcfb;--accent:#2a78d6;--soft:#eef3fb}
body{background:var(--bg);color:var(--ink);font:15px/1.6 -apple-system,'Segoe UI',Helvetica,Arial,sans-serif;
     margin:0;padding:32px 16px}
main{max-width:880px;margin:0 auto}
h1{font-size:26px;line-height:1.25;margin:0 0 6px}
h2{font-size:20px;margin:34px 0 8px;padding-top:14px;border-top:1px solid var(--line)}
h3{font-size:16px;margin:22px 0 6px}
p,li{color:var(--ink)} ul,ol{padding-left:22px}
table{border-collapse:collapse;width:100%;margin:10px 0 16px;font-size:13.5px;display:block;overflow-x:auto}
th,td{border-bottom:1px solid var(--line);padding:6px 9px;text-align:left;vertical-align:top}
th{color:var(--ink2);font-weight:600;background:#f4f3f0}
figure{margin:14px 0 18px} img{max-width:100%;height:auto;border:1px solid var(--line)}
aside{background:var(--soft);border-left:3px solid var(--accent);padding:10px 14px;margin:12px 0;color:var(--ink)}
code{font-size:13px;background:#f1f0ec;padding:1px 4px;border-radius:3px}
@media print{body{padding:0;font-size:12.5px} h2{break-after:avoid} table,figure{break-inside:avoid}}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='.')
    a = ap.parse_args()
    root = Path(a.root).resolve()
    fig_dir = root / 'week 14/visualizations/figures'
    fid = example_figure(root, fig_dir / '02_forecast_example.png')
    print('example facility:', fid)
    doc = root / 'week 14/documents/week14_report.md'
    md = doc.read_text()
    title = md.splitlines()[0].lstrip('# ').strip()
    page = (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>'
            f'<style>{CSS}</style></head><body><main>{to_html(md, doc.parent)}</main></body></html>')
    out = doc.with_suffix('.html')
    out.write_text(page)
    print('wrote', out.relative_to(root))
    if Path(CHROME).exists():
        pdf = doc.with_suffix('.pdf')
        subprocess.run([CHROME, '--headless', '--disable-gpu', '--no-pdf-header-footer',
                        f'--print-to-pdf={pdf}', out.as_uri()], check=True, capture_output=True)
        print('wrote', pdf.relative_to(root))


if __name__ == '__main__':
    main()
