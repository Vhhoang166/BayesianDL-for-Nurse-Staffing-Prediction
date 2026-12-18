"""Causal same-cluster covariate sharing, with a matched Ridge/ARX control."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

METHODS=['Local','Sharing','Validation gate']
def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_json(path,value): Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def load(root,quarters):
    frames=[]
    for q in quarters:
        f=pd.read_csv(root/'dataset'/f'pbj_data_florida_with_rating_q{q}_2024.csv',
                      usecols=['PROVNUM','PROVNAME','WorkDate','MDScensus','Hrs_CNA'],dtype={'PROVNUM':str})
        f['date']=pd.to_datetime(f.WorkDate.astype(str),format='%Y%m%d')
        f['y']=np.where(f.MDScensus.gt(0)&f.Hrs_CNA.ge(0),60*f.Hrs_CNA/f.MDScensus,np.nan)
        frames.append(f)
    d=pd.concat(frames,ignore_index=True)
    if d.duplicated(['PROVNUM','date']).any(): raise ValueError('Duplicate facility-day')
    return d
def target_features(y):
    y=np.asarray(y,float)
    assert len(y)>=14
    return np.r_[y[-np.arange(1,15)],np.mean(y[-7:]),np.mean(y[-14:]),np.std(y[-7:],ddof=0),np.ptp(y[-7:])]
TARGET_NAMES=[f'cna_lag{i}' for i in range(1,15)]+['cna_mean7','cna_mean14','cna_std7','cna_range7']
def vector(target,peers,columns,recipe):
    x=list(target_features(target)[columns])
    for history in peers:
        x.append(float(history[-1]))
        if recipe=='lag1_mean7': x.append(float(np.mean(history[-7:])))
    return np.array(x,float)
def design(target,peers,columns,recipe):
    return np.array([vector(target[:i],[p[:i] for p in peers],columns,recipe) for i in range(14,len(target))])
def fit(x,y,alpha):
    if not np.isfinite(x).all() or not np.isfinite(y).all(): raise ValueError('Nonfinite fitting input')
    scaler=StandardScaler().fit(x)
    ym=float(np.mean(y));ys=max(float(np.std(y,ddof=0)),1e-8)
    estimator=Ridge(alpha=alpha).fit(scaler.transform(x),(y-ym)/ys)
    return dict(scaler=scaler,estimator=estimator,y_mean=ym,y_std=ys,alpha=alpha)
def predict(model,x):
    return np.maximum(0.,model['y_mean']+model['y_std']*model['estimator'].predict(model['scaler'].transform(np.atleast_2d(x))))
def forecast(model,target,peers,columns,recipe,horizon=3,trace=False):
    # The caller supplies only observations up to the origin, never future arrays.
    t=np.array(target,float,copy=True);p=[np.array(a,float,copy=True) for a in peers]
    out=[];steps=[]
    for h in range(1,horizon+1):
        x=vector(t,p,columns,recipe);v=float(predict(model,x)[0]);out.append(v)
        if trace: steps.append(dict(horizon=h,input_vector=x.tolist(),prediction=v,
                                    newest_target_input=float(t[-1]),peer_last_values=[float(a[-1]) for a in p]))
        t=np.r_[t,v]
        p=[np.r_[a,a[-1]] for a in p]
    return (np.array(out),steps) if trace else np.array(out)
def normalize(m):
    values=m[np.triu_indices_from(m,1)];lo,hi=values.min(),values.max()
    out=np.zeros_like(m) if np.isclose(lo,hi) else (m-lo)/(hi-lo)
    np.fill_diagonal(out,0);return out
def dtw_matrix(z,window=14,batch=48):
    n,length=z.shape;result=np.zeros((n,n))
    for start in range(0,n,batch):
        a=z[start:start+batch];shape=(len(a),n);infinity=np.full(shape,np.inf)
        previous=[infinity]*(length+1);previous[0]=np.zeros(shape)
        for i in range(1,length+1):
            current=[infinity]*(length+1)
            for j in range(max(1,i-window),min(length,i+window)+1):
                cost=np.abs(a[:,i-1,None]-z[None,:,j-1])
                current[j]=cost+np.minimum(np.minimum(previous[j],current[j-1]),previous[j-1])
            previous=current
        result[start:start+len(a)]=previous[length]
        print(f'Jan-Jun DTW: {min(start+batch,n)}/{n}',flush=True)
    result=(result+result.T)/2;np.fill_diagonal(result,0);return result
def metrics(frame,keys):
    rows=[]
    for identity,g in frame.groupby(keys,sort=True):
        if not isinstance(identity,tuple): identity=(identity,)
        e=g.prediction-g.actual;ok=g.actual>1
        rows.append(dict(zip(keys,identity),n=len(g),mae=float(e.abs().mean()),rmse=float(np.sqrt(np.mean(e**2))),
                         mape=float(np.mean(e[ok].abs()/g.loc[ok,'actual'])*100) if ok.any() else None,
                         mape_n=int(ok.sum()),mape_excluded=int((~ok).sum()),bias=float(e.mean())))
    return pd.DataFrame(rows)
