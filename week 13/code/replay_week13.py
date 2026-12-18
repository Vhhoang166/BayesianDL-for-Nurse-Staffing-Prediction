"""Reproduce all saved Q4 predictions from the frozen models; no fitting."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from run_week13 import NEURAL, Q4, Network, data, dump, evaluate, sha


def replay(root, out):
    torch.set_num_threads(1)
    protocol=json.loads((out/'protocol.json').read_text());ids=protocol['ids']
    lock=json.loads((out/'q4_model_lock.json').read_text())
    static=json.loads((out/'static_inputs.json').read_text())['values']
    y,_=data(root,[1,2,3,4],ids)
    keys=['family','scenario','scope','seed','facility','horizon','date']
    stored=pd.read_csv(out/'q4_predictions.csv.gz',dtype={'facility':str},parse_dates=['date','origin']).set_index(keys).sort_index()
    total=0;delta=0.
    for row in lock['models']:
        family,scenario,scope,seed,unit=(row[k] for k in ['family','scenario','scope','seed','unit'])
        path=out/'models'/row['path'];assert sha(path)==row['sha256']
        norm={k:np.array(v) if isinstance(v,list) else v for k,v in row['scaler'].items()}
        if family in NEURAL:
            model=Network(family,row['setting'],len(norm['em']))
            model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));model.eval()
        else:
            model=joblib.load(path)
        p=pd.concat(evaluate((model,norm),y,ids if scope=='Global' else [unit],Q4,scenario,static))
        p=p.assign(family=family,scenario=scenario,scope=scope,seed=seed).set_index(keys)
        actual=stored.loc[p.index]
        assert p.origin.equals(actual.origin)
        np.testing.assert_allclose(p.actual,actual.actual,rtol=1e-12)
        np.testing.assert_allclose(p.prediction,actual.prediction,atol=1e-5,rtol=1e-6)
        delta=max(delta,float(np.max(np.abs(p.prediction-actual.prediction))))
        total+=len(p)
    assert total==len(stored)
    dump(out/'checkpoint_replay.json',dict(models=len(lock['models']),predictions=total,maximum_absolute_difference=delta))
    print(f'Replayed {total:,} predictions from {len(lock["models"])} final checkpoints; maximum absolute difference {delta:.3g}.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();replay(a.root.resolve(),a.out.resolve())
