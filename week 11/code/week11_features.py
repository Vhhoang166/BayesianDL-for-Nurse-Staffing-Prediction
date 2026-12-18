"""One history-only candidate dictionary, used by every Week 11 family."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

SOURCES = [
 ('cna','60 * Hrs_CNA / MDScensus','CNA minutes per resident-day','Recent CNA staffing'),
 ('residents','MDScensus','residents','Recent resident load'),
 ('rn','Hrs_RN','reported hours','Recent reported RN staffing'),
 ('lpn','Hrs_LPN','reported hours','Recent reported LPN staffing'),
 ('rn_don','Hrs_RNDON','reported hours','History of the reported Hrs_RNDON field'),
 ('rn_admin','Hrs_RNadmin','reported hours','History of the reported Hrs_RNadmin field'),
 ('lpn_admin','Hrs_LPNadmin','reported hours','History of the reported Hrs_LPNadmin field'),
 ('na_training','Hrs_NAtrn','reported hours','History of the reported Hrs_NAtrn field'),
 ('med_aide','Hrs_MedAide','reported hours','History of the reported Hrs_MedAide field')]

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()

def source_hashes(root):
    paths=[]
    for folder in ['week 10/code','week 10.5/code','week 10/documents','week 10.5/documents','week 10/visualizations','week 10.5/visualizations']:
        paths += [p for p in (root/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='.DS_Store']
    return {str(p.relative_to(root)):digest(p) for p in sorted(paths)}

def dictionary():
    rows=[]
    for prefix,column,unit,meaning in SOURCES:
        lags=range(1,15) if prefix=='cna' else [1,2,3,7,14]
        for lag in lags:
            rows.append(dict(feature=f'{prefix}_lag{lag}',source=prefix,source_column=column,unit=unit,window_days=lag,
                             formula=f'For target t+1, observed source at t-{lag-1}',purpose=f'{meaning} {lag-1} days before origin',maximum_input='origin t'))
        for summary,days in [('mean7',7),('mean14',14),('std7',7),('range7',7)]:
            calculation={'mean7':'mean','mean14':'mean','std7':'population standard deviation (ddof=0)','range7':'maximum minus minimum'}[summary]
            purpose='recent level' if summary.startswith('mean') else 'recent variability'
            rows.append(dict(feature=f'{prefix}_{summary}',source=prefix,source_column=column,unit=unit,window_days=days,
                             formula=f'{calculation} over last {days} observed days through origin',purpose=f'{meaning}: {purpose}',maximum_input='origin t'))
    return pd.DataFrame(rows)

FEATURES=dictionary()
NAMES=list(FEATURES.feature)

def vector(history):
    a=np.asarray(history,float)
    if len(a)<14: raise ValueError('14 past observations required')
    result=[]
    for col,(prefix,*_) in enumerate(SOURCES):
        v=a[:,col]
        lags=range(1,15) if prefix=='cna' else [1,2,3,7,14]
        result += [v[-lag] for lag in lags]
        last7=v[-7:]
        result += [float(np.mean(last7)),float(np.mean(v[-14:])),float(np.std(last7,ddof=0)),float(np.max(last7)-np.min(last7))]
    return np.asarray(result)

def matrix(values):
    return np.asarray([vector(values[:i]) for i in range(14,len(values))]),values[14:,0]

def load_quarters(root, quarters, ids):
    frames=[]
    required=['MDScensus','Hrs_CNA']+[source[1] for source in SOURCES[2:]]
    for q in quarters:
        f=pd.read_csv(root/'dataset'/f'pbj_data_florida_with_rating_q{q}_2024.csv',dtype={'PROVNUM':str},low_memory=False)
        missing=set(required)-set(f)
        if missing: raise ValueError(f'Missing raw columns: {missing}')
        f=f.loc[f.PROVNUM.isin(ids)].copy()
        f['date']=pd.to_datetime(f.WorkDate.astype(str),format='%Y%m%d')
        for c in required: f[c]=pd.to_numeric(f[c],errors='coerce')
        f['cna']=np.where(f.MDScensus>0,60*f.Hrs_CNA/f.MDScensus,np.nan)
        frames.append(f)
    data=pd.concat(frames,ignore_index=True).sort_values(['PROVNUM','date'])
    if data.duplicated(['PROVNUM','date']).any(): raise ValueError('Duplicate facility dates')
    return data

def facility_array(data,fid,stop):
    f=data.loc[data.PROVNUM.eq(fid)].set_index('date').reindex(pd.date_range('2024-01-01',stop))
    cols=['cna','MDScensus']+[s[1] for s in SOURCES[2:]]
    raw=f[cols].astype(float)
    if raw.cna.isna().any() or (raw.cna<0).any(): raise ValueError(f'Invalid target for {fid}')
    if (raw.iloc[:,1:]<0).any().any(): raise ValueError(f'Negative history value for {fid}')
    audit=[dict(facility=fid,source=SOURCES[j][0],n=len(raw),missing=int(raw.iloc[:,j].isna().sum()),zero_fraction=float(raw.iloc[:,j].eq(0).mean()),n_unique=int(raw.iloc[:,j].nunique())) for j in range(len(cols))]
    # Only past values fill a missing record. Remaining leading NaNs are handled by fold-fitted medians.
    return raw.ffill().to_numpy(float),audit
