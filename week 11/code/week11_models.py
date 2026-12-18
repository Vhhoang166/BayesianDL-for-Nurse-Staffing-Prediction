"""Training-only selectors and frozen-parameter forecast paths."""
import copy
from dataclasses import dataclass
import warnings
import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
from week11_features import NAMES, vector

FAMILIES=['ARX','SARIMAX','RF','MLP']

@dataclass
class Prep:
    columns: list
    median: np.ndarray
    scaler: object
    basis: object=None
    def transform(self,x):
        a=np.asarray(x,float)[:,self.columns]
        a=np.where(np.isfinite(a),a,self.median)
        a=self.scaler.transform(a)
        return a if self.basis is None else a@self.basis

def preprocess(x,columns,rank_reduce=False,tolerance=1e-10):
    a=np.asarray(x,float)[:,columns]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        median=np.nanmedian(a,axis=0)
    median=np.where(np.isfinite(median),median,0.)
    a=np.where(np.isfinite(a),a,median)
    scaler=StandardScaler().fit(a)
    basis=None
    if rank_reduce:
        _,s,vt=np.linalg.svd(scaler.transform(a),full_matrices=False)
        keep=s>max(float(s[0]),1.)*tolerance
        basis=vt[keep].T
        if not keep.any(): raise ValueError('Zero-rank design')
    return Prep(columns,median,scaler,basis)

@dataclass
class Forecaster:
    family: str
    prep: object
    estimator: object
    y_mean: float
    y_std: float
    epochs: int=0
    converged: bool=True
    def predict(self,x):
        z=self.prep.transform(x)
        if self.family=='SARIMAX': pred=np.asarray(self.estimator.forecast(len(z),exog=z))
        else: pred=np.asarray(self.estimator.predict(z))
        return np.maximum(0.,self.y_mean+self.y_std*pred)
    def fitted(self,x):
        if self.family=='SARIMAX': return np.maximum(0.,self.y_mean+self.y_std*np.asarray(self.estimator.fittedvalues))
        return self.predict(x)
    def validation(self,x,y):
        if self.family!='SARIMAX': return self.predict(x)
        extended=self.estimator.extend((y-self.y_mean)/self.y_std,exog=self.prep.transform(x))
        return np.maximum(0.,self.y_mean+self.y_std*np.asarray(extended.fittedvalues))

def fit(family,x,y,columns,setting,seed,config,xval=None,yval=None,epochs=None,final=False):
    prep=preprocess(x,columns,rank_reduce=family=='SARIMAX',tolerance=config['sarimax_rank_tolerance'])
    z=prep.transform(x)
    ym,ys=float(y.mean()),max(float(y.std(ddof=0)),1e-8)
    target=(y-ym)/ys
    if family=='ARX': estimator=Ridge(**setting).fit(z,target)
    elif family=='RF': estimator=RandomForestRegressor(**setting,random_state=seed,n_jobs=1).fit(z,target)
    elif family=='SARIMAX':
        kwargs={k:tuple(v) for k,v in setting.items()}
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            estimator=SARIMAX(target,exog=z,trend='c',enforce_stationarity=True,enforce_invertibility=True,**kwargs).fit(
                disp=False,maxiter=config['sarimax_final_maxiter'] if final else config['sarimax_maxiter'])
        if not estimator.mle_retvals.get('converged',False): raise RuntimeError('SARIMAX did not converge')
    elif family=='MLP':
        setting=dict(setting,hidden_layer_sizes=tuple(setting['hidden_layer_sizes']))
        estimator=MLPRegressor(**setting,batch_size=32,shuffle=False,max_iter=1,random_state=seed)
        best_score,best_epoch,best_estimator,wait=np.inf,0,None,0
        maximum=epochs if epochs is not None else config['mlp_max_epochs']
        for epoch in range(1,maximum+1):
            estimator.partial_fit(z,target)
            if epochs is None and (epoch%config['mlp_check_every']==0 or epoch==maximum):
                pred=np.maximum(0.,ym+ys*estimator.predict(prep.transform(xval)))
                score=float(np.mean(np.abs(yval-pred)))
                if score<best_score-config['mlp_min_delta']:
                    best_score,best_epoch,best_estimator,wait=score,epoch,copy.deepcopy(estimator),0
                else: wait+=1
                if wait>=config['mlp_patience_checks']: break
        if epochs is None: estimator,epochs=best_estimator,best_epoch
    else: raise ValueError(family)
    return Forecaster(family,prep,estimator,ym,ys,int(epochs or 0))

def rank_features(x,y,family,seed):
    prep=preprocess(x,list(range(x.shape[1])))
    z=prep.transform(x)
    active=np.std(z,axis=0)>1e-12
    rx=rankdata(z,axis=0); ry=rankdata(y)
    centered=rx-rx.mean(axis=0); cy=ry-ry.mean()
    denominator=np.sqrt(np.sum(centered**2,axis=0)*np.sum(cy**2))
    correlation=np.divide(np.abs(centered.T@cy),denominator,out=np.zeros(z.shape[1]),where=denominator>0)
    scores=correlation.copy()
    if family=='RF':
        estimator=RandomForestRegressor(n_estimators=100,max_depth=4,min_samples_leaf=5,random_state=seed,n_jobs=1).fit(z,y)
        scores=estimator.feature_importances_
    elif family=='MLP':
        scores=np.zeros(z.shape[1]); scores[active]=mutual_info_regression(z[:,active],y,random_state=seed,n_neighbors=3,n_jobs=1)
    eligible=[j for j in range(14,len(NAMES)) if active[j]]
    order=sorted(eligible,key=lambda j:(-float(scores[j]),-float(correlation[j]),j))
    return order,scores,active

def recipes(order,active,config):
    result=[]
    summaries=[NAMES.index('cna_'+s) for s in config['summaries']]
    for p in config['p_candidates']:
        for recipe in config['recipes']:
            extra=[] if recipe=='lags_only' else summaries if recipe=='cna_summaries' else order[:int(recipe.replace('ranked',''))]
            columns=sorted(set(list(range(p))+[j for j in extra if active[j]]))
            result.append(dict(p=p,recipe=recipe,columns=columns,eligible_sets=['CNA-only','Expanded'] if recipe in ['lags_only','cna_summaries'] else ['Expanded']))
    return result

def path(model,history,horizon=3):
    """The function receives ONLY the observed prefix. No future array is accepted."""
    working=np.array(history,float,copy=True)
    state=model.estimator if model.family=='SARIMAX' else None
    forecasts=[]
    for h in range(horizon):
        x=vector(working).reshape(1,-1)
        if state is None: prediction=float(model.predict(x)[0])
        else:
            z=model.prep.transform(x)
            prediction=max(0.,model.y_mean+model.y_std*float(np.asarray(state.forecast(1,exog=z))[0]))
            if h+1<horizon: state=state.extend([(prediction-model.y_mean)/model.y_std],exog=z,validate_specification=False)
        next_row=working[-1].copy() # Unknown resident and staffing covariates persist at origin values.
        next_row[0]=prediction
        working=np.vstack([working,next_row])
        forecasts.append(prediction)
    return np.asarray(forecasts)

def observe(model,history,new_actual):
    if model.family=='SARIMAX':
        z=model.prep.transform(vector(history).reshape(1,-1))
        model.estimator=model.estimator.extend([(new_actual-model.y_mean)/model.y_std],exog=z,validate_specification=False)
