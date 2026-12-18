"""Benchmark v3 data: daily panels, calendar, home characteristics and groups."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, cohort_ids, load_panel  # noqa: E402

# AHCA local health planning districts, grouped into three regions.
DISTRICTS = {
    1: ['Escambia', 'Okaloosa', 'Santa Rosa', 'Walton'],
    2: ['Bay', 'Calhoun', 'Franklin', 'Gadsden', 'Gulf', 'Holmes', 'Jackson', 'Jefferson', 'Leon', 'Liberty',
        'Madison', 'Taylor', 'Wakulla', 'Washington'],
    3: ['Alachua', 'Bradford', 'Citrus', 'Columbia', 'Dixie', 'Gilchrist', 'Hamilton', 'Hernando', 'Lafayette',
        'Lake', 'Levy', 'Marion', 'Putnam', 'Sumter', 'Suwannee', 'Union'],
    4: ['Baker', 'Clay', 'Duval', 'Flagler', 'Nassau', 'St. Johns', 'Volusia'],
    5: ['Pasco', 'Pinellas'],
    6: ['Hardee', 'Highlands', 'Hillsborough', 'Manatee', 'Polk'],
    7: ['Brevard', 'Orange', 'Osceola', 'Seminole'],
    8: ['Charlotte', 'Collier', 'De Soto', 'Glades', 'Hendry', 'Lee', 'Sarasota'],
    9: ['Indian River', 'Martin', 'Okeechobee', 'Palm Beach', 'St. Lucie'],
    10: ['Broward'],
    11: ['Miami-Dade', 'Monroe'],
}
REGION_OF_DISTRICT = {d: ('North' if d <= 4 else 'Central' if d <= 7 else 'South') for d in DISTRICTS}
COUNTY_REGION = {c: REGION_OF_DISTRICT[d] for d, cs in DISTRICTS.items() for c in cs}
GROUP_ORDER = {
    'size_group': ['<=100 beds', '101-120 beds', '>120 beds'],
    'ownership': ['For profit', 'Non profit', 'Government'],
    'quality': ['Low (1-2 stars)', 'Medium (3 stars)', 'High (4-5 stars)', 'No rating'],
    'staffing_quality': ['Low (1-2 stars)', 'Medium (3 stars)', 'High (4-5 stars)', 'No rating'],
    'region': ['North', 'Central', 'South'],
    'urbanicity': ['Metro', 'Non-metro'],
}


def homes(ids=None):
    """One row per home: groups and characteristics (Sep 2025 snapshot; county from PBJ Q4 2025)."""
    ids = ids or cohort_ids()
    m = pd.read_csv(ROOT / 'week 14/visualizations/cohort/cohort_2025.csv', dtype={'PROVNUM': str}).set_index('PROVNUM').loc[ids]
    pbj = (pd.read_csv(ROOT / 'dataset/pbj_fl_2025q4.csv', dtype=str, usecols=['PROVNUM', 'COUNTY_NAME', 'COUNTY_FIPS'])
           .drop_duplicates('PROVNUM').set_index('PROVNUM').loc[ids])
    rucc = pd.read_csv(ROOT / 'dataset/rucc_2023.csv', encoding='latin-1', dtype=str)
    rucc = rucc[(rucc.State == 'FL') & (rucc.Attribute == 'RUCC_2023')].set_index('FIPS').Value.astype(int)
    out = pd.DataFrame(index=pd.Index(ids, name='PROVNUM'))
    out['size_group'] = m.size_group
    out['certified_beds'] = m.certified_beds.astype(float)
    out['ownership'] = m.ownership_type.str.split(' - ').str[0]
    r = m.overall_rating
    out['rating'] = r
    out['quality'] = np.select([r.isna(), r <= 2, r == 3], ['No rating', 'Low (1-2 stars)', 'Medium (3 stars)'],
                               'High (4-5 stars)')
    # CMS staffing star rating (same Provider Info snapshot, Sep 2025). Used only for grouping results.
    pi = pd.read_csv(ROOT / 'dataset/provider_info_2025-09-24.csv', dtype=str,
                     usecols=['CMS Certification Number (CCN)', 'Staffing Rating'])
    sr = pd.to_numeric(pi.set_index('CMS Certification Number (CCN)')['Staffing Rating'], errors='coerce')
    sr = sr[~sr.index.duplicated()].reindex(ids)
    out['staffing_rating'] = sr.values
    out['staffing_quality'] = np.select([sr.isna(), sr <= 2, sr == 3],
                                        ['No rating', 'Low (1-2 stars)', 'Medium (3 stars)'], 'High (4-5 stars)')
    out['county'] = pbj.COUNTY_NAME
    out['region'] = pbj.COUNTY_NAME.map(COUNTY_REGION)
    out['rucc'] = ('12' + pbj.COUNTY_FIPS.str.zfill(3)).map(rucc)
    out['urbanicity'] = np.where(out.rucc <= 3, 'Metro', 'Non-metro')
    assert out.region.notna().all() and out.rucc.notna().all()
    return out


def static_matrix(h):
    """Numeric home characteristics for pooled models (standardized / one-hot)."""
    beds = (h.certified_beds - h.certified_beds.mean()) / h.certified_beds.std()
    rating = h.rating.fillna(h.rating.mean())
    cols = {'beds_z': beds, 'rating_z': (rating - rating.mean()) / rating.std(),
            'rating_missing': h.rating.isna().astype(float), 'urban': (h.urbanicity == 'Metro').astype(float)}
    for o in ('For profit', 'Non profit'):
        cols[f'own_{o}'] = (h.ownership == o).astype(float)
    for g in ('North', 'Central'):
        cols[f'region_{g}'] = (h.region == g).astype(float)
    return pd.DataFrame(cols).to_numpy(float), list(cols)


def calendar(dates):
    """Calendar features of a target date: day-of-week sin/cos, weekend, US federal holiday, month sin/cos."""
    import holidays
    d = pd.DatetimeIndex(dates)
    hol = holidays.US(years=sorted(set(d.year)))
    dow = d.dayofweek.to_numpy()
    mon = d.month.to_numpy()
    return np.column_stack([np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7), (dow >= 5).astype(float),
                            np.array([x in hol for x in d.date], float),
                            np.sin(2 * np.pi * mon / 12), np.cos(2 * np.pi * mon / 12)])


def panel(quarters, ids=None):
    return load_panel(quarters, ids or cohort_ids())
