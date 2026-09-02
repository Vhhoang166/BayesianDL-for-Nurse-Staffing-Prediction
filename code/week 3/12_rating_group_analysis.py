"""
Group D: Quality Rating (2-5 stars; 1-star excluded). Same visualization types as Groups A/B/C:
- Side-by-side facility grids (like 20_a_group_XX)
- Overlay charts (Census, RN minutes)
- Pearson correlation matrices (Census, RN minutes)
- DTW distance matrices (Census, RN minutes, Z-score normalized)

All outputs saved to visualizations/week3/.
If pbj_data_florida_with_rating_q2_2025.csv has no rating, uses synthetic rating (quintile of mean RN ratio) so script runs.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os

warnings.filterwarnings('ignore')
sns.set_style('whitegrid')

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
DATA_DIR = os.path.join(ROOT, "dataset")
VIZ_DIR = os.path.join(ROOT, "visualizations")
OUTPUT_DIR = os.path.join(VIZ_DIR, "week3")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Try Florida-with-rating first; fallback to all_states and synthetic rating
FL_WITH_RATING = os.path.join(DATA_DIR, "pbj_data_florida_with_rating_q2_2025.csv")
PBJ_ALL = os.path.join(DATA_DIR, "pbj_data_all_states_q2_2025.csv")

print('='*80)
print('GROUP D: QUALITY RATING (2-5 STARS, 1-STAR EXCLUDED)')
print('Output folder:', OUTPUT_DIR)
print('='*80)

# Load Florida data
if os.path.exists(FL_WITH_RATING):
    fl_df = pd.read_csv(FL_WITH_RATING)
else:
    df = pd.read_csv(PBJ_ALL)
    fl_df = df[df['STATE'] == 'FL'].copy()
    fl_df['overall_rating'] = np.nan

fl_df['WorkDate'] = pd.to_datetime(fl_df['WorkDate'], format='%Y%m%d')

# Facility-level info and optional rating
facility_info = fl_df.groupby('PROVNUM').agg({
    'PROVNAME': 'first', 'CITY': 'first', 'COUNTY_NAME': 'first', 'WorkDate': 'count'
}).reset_index()
facility_info.columns = ['PROVNUM', 'PROVNAME', 'CITY', 'COUNTY_NAME', 'Record_Count']
facility_info = facility_info[facility_info['Record_Count'] >= 50]

# Get one rating per facility (from merged column or daily if needed)
if 'overall_rating' in fl_df.columns and fl_df['overall_rating'].notna().any():
    rating_per_fac = fl_df.groupby('PROVNUM')['overall_rating'].first()
    facility_info = facility_info.merge(
        rating_per_fac.rename('overall_rating').reset_index(), on='PROVNUM', how='left'
    )
    use_synthetic = facility_info['overall_rating'].isna().all()
else:
    facility_info['overall_rating'] = np.nan
    use_synthetic = True

# Synthetic rating: 1-5 by quintile of mean RN minutes per resident (so script runs without CMS rating file)
if use_synthetic:
    print('   No CMS star rating in data. Using synthetic rating (quintile of mean RN min/resident) for Group D.')
    rn_ratio = fl_df.copy()
    rn_ratio['RN_Ratio'] = (rn_ratio['Hrs_RN'] / (rn_ratio['MDScensus'] + 1)) * 60
    mean_rn = rn_ratio.groupby('PROVNUM')['RN_Ratio'].mean().reindex(facility_info['PROVNUM'])
    # Assign by position (.values) so alignment is correct (mean_rn index is PROVNUM, not facility_info index)
    facility_info['overall_rating'] = pd.qcut(mean_rn.rank(method='first'), q=5, labels=[1, 2, 3, 4, 5]).astype(int).values
else:
    # Real ratings: may contain NaN; convert to numeric and clip 1-5 (NaN preserved)
    facility_info['overall_rating'] = pd.to_numeric(facility_info['overall_rating'], errors='coerce').clip(1, 5)
    # Use only facilities with valid rating (skip NaN; choose other facilities)
    facility_info = facility_info.dropna(subset=['overall_rating']).copy()

# Group D: 5-star, 4-star, 3-star, 2-star only (1-star excluded); up to 4 facilities per rating
RATING_ORDER = [5, 4, 3, 2]
group_d_rating_facilities = {}
for r in RATING_ORDER:
    sub = facility_info[facility_info['overall_rating'] == r].sort_values('Record_Count', ascending=False)
    facs = sub['PROVNUM'].head(4).tolist()
    if len(facs) >= 2:
        group_d_rating_facilities[r] = facs
    else:
        group_d_rating_facilities[r] = facs  # allow 1 for display

# Flatten for grid plots (4 per image)
group_d_facilities = []
for r in RATING_ORDER:
    group_d_facilities.extend(group_d_rating_facilities.get(r, []))

print('   Group D by rating:')
for r in RATING_ORDER:
    n = len(group_d_rating_facilities.get(r, []))
    if n:
        print(f'      {r}-star: {n} facilities')

# ---- 1) Side-by-side facility grids (like 20_x_group_XX): 4 facilities per image ----
def plot_facility_grid(facilities, title_prefix, img_idx):
    n = len(facilities)
    if n == 0:
        return
    fig, axes = plt.subplots(3, n, figsize=(6*n, 13))
    if n == 1:
        axes = axes.reshape(-1, 1)
    fig.suptitle(f'{title_prefix} (Facilities {img_idx*4+1}-{img_idx*4+n}) | Raw Data', fontsize=14, fontweight='bold', y=0.995)
    for col, provnum in enumerate(facilities):
        fd = fl_df[fl_df['PROVNUM'] == provnum].copy().sort_values('WorkDate')
        name = fd['PROVNAME'].iloc[0] if 'PROVNAME' in fd.columns else str(provnum)
        city = fd['CITY'].iloc[0] if 'CITY' in fd.columns else 'N/A'
        county = fd['COUNTY_NAME'].iloc[0] if 'COUNTY_NAME' in fd.columns else 'N/A'
        r = facility_info[facility_info['PROVNUM']==provnum]['overall_rating'].iloc[0]
        fd['RN_Ratio'] = (fd['Hrs_RN'] / (fd['MDScensus'] + 1)) * 60
        # Census
        axes[0, col].plot(fd['WorkDate'], fd['MDScensus'], color='darkblue', alpha=0.7, linewidth=1)
        axes[0, col].set_title(f'{name[:25]}\n{city}, {county} | {int(r)}-star', fontsize=9)
        axes[0, col].set_ylabel('Census')
        axes[0, col].grid(True, alpha=0.3)
        # Staffing hours
        axes[1, col].plot(fd['WorkDate'], fd['Hrs_CNA'], label='CNA', color='green', alpha=0.7)
        axes[1, col].plot(fd['WorkDate'], fd['Hrs_RN'], label='RN', color='red', alpha=0.7)
        axes[1, col].plot(fd['WorkDate'], fd['Hrs_LPN'], label='LPN', color='blue', alpha=0.7)
        axes[1, col].set_ylabel('Hours')
        if col == 0:
            axes[1, col].legend(fontsize=7)
        axes[1, col].grid(True, alpha=0.3)
        # RN minutes per resident
        axes[2, col].plot(fd['WorkDate'], fd['RN_Ratio'], color='red', alpha=0.7)
        axes[2, col].set_ylabel('RN Min/Resident')
        axes[2, col].set_xlabel('Date')
        axes[2, col].grid(True, alpha=0.3)
    for ax in axes.ravel():
        ax.tick_params(axis='x', rotation=45, labelsize=7)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    path = os.path.join(OUTPUT_DIR, f'20_d_group_{img_idx+1:02d}.png')
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print('      Saved:', path)

print('\n1. Group D facility grids (4 per image)...')
for i in range(0, len(group_d_facilities), 4):
    chunk = group_d_facilities[i:i+4]
    plot_facility_grid(chunk, 'Group D: Same Quality Rating', i // 4)

# ---- 2) Overlay charts: Census and RN minutes by rating (2x2 for 4 rating levels) ----
def overlay_census_and_rn():
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle('Group D - Census Overlay by Quality Rating (2–5 star)', fontsize=16, fontweight='bold', y=0.995)
    ax_flat = axes.ravel()
    for idx, r in enumerate(RATING_ORDER):
        facs = group_d_rating_facilities.get(r, [])
        if idx >= len(ax_flat):
            break
        ax = ax_flat[idx]
        for provnum in facs:
            fd = fl_df[fl_df['PROVNUM'] == provnum].copy().sort_values('WorkDate')
            label = (fd['PROVNAME'].iloc[0] if 'PROVNAME' in fd.columns else str(provnum))[:20]
            ax.plot(fd['WorkDate'], fd['MDScensus'], linewidth=1.2, alpha=0.7, label=f'{label} ({provnum})')
        ax.set_title(f'{r}-star ({len(facs)} facilities)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Census')
        ax.legend(fontsize=7, ncol=1)
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis='x', rotation=45, labelsize=8)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.savefig(os.path.join(OUTPUT_DIR, '34_group_d_census_overlay.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print('   Saved: 34_group_d_census_overlay.png')

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle('Group D - RN Staffing Minutes Overlay by Quality Rating (2–5 star)', fontsize=16, fontweight='bold', y=0.995)
    ax_flat = axes.ravel()
    for idx, r in enumerate(RATING_ORDER):
        facs = group_d_rating_facilities.get(r, [])
        if idx >= len(ax_flat):
            break
        ax = ax_flat[idx]
        for provnum in facs:
            fd = fl_df[fl_df['PROVNUM'] == provnum].copy().sort_values('WorkDate')
            fd['RN_Ratio'] = (fd['Hrs_RN'] / (fd['MDScensus'] + 1)) * 60
            label = (fd['PROVNAME'].iloc[0] if 'PROVNAME' in fd.columns else str(provnum))[:20]
            ax.plot(fd['WorkDate'], fd['RN_Ratio'], linewidth=1.2, alpha=0.7, label=f'{label} ({provnum})')
        ax.set_title(f'{r}-star ({len(facs)} facilities)', fontsize=12, fontweight='bold')
        ax.set_ylabel('RN Min/Resident')
        ax.legend(fontsize=7, ncol=1)
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis='x', rotation=45, labelsize=8)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.savefig(os.path.join(OUTPUT_DIR, '35_group_d_rn_minutes_overlay.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print('   Saved: 35_group_d_rn_minutes_overlay.png')

print('\n2. Group D overlay charts...')
overlay_census_and_rn()

# ---- 3) Pearson correlation matrices ----
def get_series_census(facs):
    return {p: fl_df[fl_df['PROVNUM']==p].drop_duplicates('WorkDate').sort_values('WorkDate')['MDScensus'].values for p in facs}

def get_series_rn(facs):
    out = {}
    for p in facs:
        fd = fl_df[fl_df['PROVNUM']==p].copy()
        fd['RN_Ratio'] = (fd['Hrs_RN'] / (fd['MDScensus'] + 1)) * 60
        out[p] = fd.drop_duplicates('WorkDate').sort_values('WorkDate')['RN_Ratio'].values
    return out

def corr_matrix(facilities, series_dict):
    if len(facilities) < 2:
        return np.array([[1.0]])
    pdf = pd.DataFrame(series_dict)
    return pdf.corr(method='pearson').values

def plot_corr_heatmap(ax, C, facs, title):
    if len(facs) < 2:
        ax.text(0.5, 0.5, 'Need ≥2 facilities', ha='center', va='center')
        ax.set_title(title)
        return
    labels = [str(p) for p in facs]
    sns.heatmap(C, xticklabels=labels, yticklabels=labels, ax=ax, annot=True, fmt='.2f',
                cmap='coolwarm', vmin=-1, vmax=1, annot_kws={'size': 8}, cbar_kws={'shrink': 0.7})
    ax.set_title(title, fontsize=11, fontweight='bold')

print('\n3. Group D Pearson correlation matrices...')
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
fig.suptitle('Group D - Census Correlation by Quality Rating (2–5 star)', fontsize=16, fontweight='bold', y=0.995)
ax_flat = axes.ravel()
for idx, r in enumerate(RATING_ORDER):
    facs = group_d_rating_facilities.get(r, [])
    if idx >= len(ax_flat):
        break
    series_dict = get_series_census(facs)
    C = corr_matrix(facs, series_dict)
    plot_corr_heatmap(ax_flat[idx], C, facs, f'{r}-star ({len(facs)} facilities)')
plt.tight_layout(rect=[0, 0, 1, 0.98])
plt.savefig(os.path.join(OUTPUT_DIR, '36_group_d_census_corr.png'), dpi=300, bbox_inches='tight')
plt.close()
print('   Saved: 36_group_d_census_corr.png')

fig, axes = plt.subplots(2, 2, figsize=(14, 12))
fig.suptitle('Group D - RN Minutes Correlation by Quality Rating (2–5 star)', fontsize=16, fontweight='bold', y=0.995)
ax_flat = axes.ravel()
for idx, r in enumerate(RATING_ORDER):
    facs = group_d_rating_facilities.get(r, [])
    if idx >= len(ax_flat):
        break
    series_dict = get_series_rn(facs)
    C = corr_matrix(facs, series_dict)
    plot_corr_heatmap(ax_flat[idx], C, facs, f'{r}-star ({len(facs)} facilities)')
plt.tight_layout(rect=[0, 0, 1, 0.98])
plt.savefig(os.path.join(OUTPUT_DIR, '37_group_d_rn_minutes_corr.png'), dpi=300, bbox_inches='tight')
plt.close()
print('   Saved: 37_group_d_rn_minutes_corr.png')

# ---- 4) DTW distance matrices (Z-score normalized) ----
def zscore(x):
    x = np.asarray(x, dtype=float).ravel()
    s = x.std()
    if s == 0 or np.isnan(s):
        return np.zeros_like(x)
    return (x - x.mean()) / s

def dtw_dist(x, y, max_len=120):
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if len(x) > max_len:
        x = x[np.linspace(0, len(x)-1, max_len, dtype=int)]
    if len(y) > max_len:
        y = y[np.linspace(0, len(y)-1, max_len, dtype=int)]
    n, m = len(x), len(y)
    D = np.full((n+1, m+1), np.inf)
    D[0, 0] = 0
    for i in range(1, n+1):
        for j in range(1, m+1):
            c = abs(x[i-1] - y[j-1])
            D[i, j] = c + min(D[i-1, j], D[i, j-1], D[i-1, j-1])
    return D[n, m]

def dtw_matrix(facilities, series_dict):
    norm = {p: zscore(series_dict[p]) for p in facilities}
    n = len(facilities)
    M = np.zeros((n, n))
    for i, a in enumerate(facilities):
        for j, b in enumerate(facilities):
            if i == j:
                M[i, j] = 0
            elif i < j:
                M[i, j] = M[j, i] = dtw_dist(norm[a], norm[b])
    return M

def plot_dtw_heatmap(ax, M, facs, title):
    if len(facs) < 2:
        ax.text(0.5, 0.5, 'Need ≥2 facilities', ha='center', va='center')
        ax.set_title(title)
        return
    labels = [str(p) for p in facs]
    sns.heatmap(M, xticklabels=labels, yticklabels=labels, ax=ax, annot=True, fmt='.1f',
                cmap='viridis_r', annot_kws={'size': 8}, cbar_kws={'shrink': 0.7})
    ax.set_title(title, fontsize=11, fontweight='bold')

# DTW for Group D: one heatmap per star rating (within same star), 2x2 for 5/4/3/2-star
print('\n4. Group D DTW distance matrices (Z-score normalized, per star rating)...')
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
fig.suptitle('Group D - DTW Distance (Census, Z-score) by Star Rating\nLower = more similar shape within same rating', fontsize=14, fontweight='bold', y=0.995)
ax_flat = axes.ravel()
for idx, r in enumerate(RATING_ORDER):
    facs = group_d_rating_facilities.get(r, [])
    ax = ax_flat[idx]
    if len(facs) < 2:
        ax.text(0.5, 0.5, f'{r}-star: need ≥2 facilities', ha='center', va='center')
        ax.set_title(f'{r}-star ({len(facs)} facilities)')
        continue
    series_dict = get_series_census(facs)
    M = dtw_matrix(facs, series_dict)
    plot_dtw_heatmap(ax, M, facs, f'{r}-star ({len(facs)} facilities)')
plt.tight_layout(rect=[0, 0, 1, 0.98])
plt.savefig(os.path.join(OUTPUT_DIR, 'dtw_34_group_d_census.png'), dpi=300, bbox_inches='tight')
plt.close()
print('   Saved: dtw_34_group_d_census.png')

fig, axes = plt.subplots(2, 2, figsize=(14, 12))
fig.suptitle('Group D - DTW Distance (RN Min/Resident, Z-score) by Star Rating\nLower = more similar shape within same rating', fontsize=14, fontweight='bold', y=0.995)
ax_flat = axes.ravel()
for idx, r in enumerate(RATING_ORDER):
    facs = group_d_rating_facilities.get(r, [])
    ax = ax_flat[idx]
    if len(facs) < 2:
        ax.text(0.5, 0.5, f'{r}-star: need ≥2 facilities', ha='center', va='center')
        ax.set_title(f'{r}-star ({len(facs)} facilities)')
        continue
    series_dict = get_series_rn(facs)
    M = dtw_matrix(facs, series_dict)
    plot_dtw_heatmap(ax, M, facs, f'{r}-star ({len(facs)} facilities)')
plt.tight_layout(rect=[0, 0, 1, 0.98])
plt.savefig(os.path.join(OUTPUT_DIR, 'dtw_35_group_d_rn_minutes.png'), dpi=300, bbox_inches='tight')
plt.close()
print('   Saved: dtw_35_group_d_rn_minutes.png')

print('\n' + '='*80)
print('GROUP D ANALYSIS COMPLETE')
print('='*80)
print('All outputs in:', OUTPUT_DIR)
print('Files: 20_d_group_01.png .. 04.png | 34/35 overlay | 36/37 correlation | dtw_34/35 DTW (per star)')
print('       36_group_d_census_corr.png, 37_group_d_rn_minutes_corr.png')
print('       dtw_34_group_d_census.png, dtw_35_group_d_rn_minutes.png')
