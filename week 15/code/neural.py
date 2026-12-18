"""MLP, LSTM, GRU, 1-D CNN and Transformer for the Week 15 benchmark (needs PyTorch).
GRU / CNN / Transformer were added for benchmark v3 (same data, training and forecasting rules).

Same data, scaling and recursive forecasting as common.fit_predict, CNA lags only.
Architectures follow Week 13's selected settings: MLP 14 -> 16 ReLU -> 1;
LSTM with 16 hidden units reading the 14 days in order -> 1. AdamW (lr 0.003,
weight decay 0.001), 30 epochs, MSE on scaled targets, gradient clip 2.
Batch size 64 for one-home models and 256 for all-homes models (speed only).
Three seeds (17, 41, 73); the reported forecast is the mean of the three.
"""
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from torch import nn

from common import FEATURES, HORIZONS, MAX_H, WINDOW, origin_windows, scale_for, scalers, train_rows

SEEDS = (17, 41, 73)
EPOCHS = 30
WIDTH = 16


class Net(nn.Module):
    """MLP / LSTM / GRU / 1-D CNN / Transformer encoder on the 14-day CNA window (one output)."""

    def __init__(self, family):
        super().__init__()
        self.family = family
        out = WIDTH
        if family == 'MLP':
            self.body = nn.Sequential(nn.Linear(WINDOW, WIDTH), nn.ReLU())
        elif family == 'LSTM':
            self.body = nn.LSTM(input_size=1, hidden_size=WIDTH, batch_first=True)
        elif family == 'GRU':
            self.body = nn.GRU(input_size=1, hidden_size=WIDTH, batch_first=True)
        elif family == 'CNN':
            self.body = nn.Sequential(nn.Conv1d(1, WIDTH, 3, padding=1), nn.ReLU(), nn.Flatten())
            out = WIDTH * WINDOW
        elif family == 'Transformer':
            self.inp = nn.Linear(1, WIDTH)
            self.pos = nn.Parameter(torch.zeros(1, WINDOW, WIDTH))
            self.body = nn.TransformerEncoder(nn.TransformerEncoderLayer(WIDTH, nhead=2, dim_feedforward=2 * WIDTH,
                                                                         dropout=0.0, batch_first=True), 1)
        else:
            raise ValueError(family)
        self.head = nn.Linear(out, 1)

    def forward(self, x):
        if self.family in ('LSTM', 'GRU'):
            v = self.body(x.unsqueeze(-1))[0][:, -1]
        elif self.family == 'CNN':
            v = self.body(x.unsqueeze(1))
        elif self.family == 'Transformer':
            v = self.body(self.inp(x.unsqueeze(-1)) + self.pos)[:, -1]
        else:
            v = self.body(x)
        return self.head(v).squeeze(1)


def train(family, X, y, seed, batch):
    torch.manual_seed(seed)
    net = Net(family)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.001)
    X, y = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed + 1)
    for _ in range(EPOCHS):
        for ix in torch.randperm(len(X), generator=gen).split(batch):
            opt.zero_grad()
            loss = nn.functional.mse_loss(net(X[ix]), y[ix])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
    return net.eval()


def recursive(net, w):
    out = np.full((len(w), len(HORIZONS)), np.nan)
    ok = np.isfinite(w).all(1)
    x = torch.as_tensor(w[ok], dtype=torch.float32)
    path = []
    with torch.no_grad():
        for _ in range(MAX_H):
            p = net(x)
            path.append(p.numpy())
            x = torch.cat([x[:, 1:], p[:, None]], dim=1)
    for k, h in enumerate(HORIZONS):
        out[ok, k] = path[h - 1]
    return out


def _local(j, family, cna, sc, fit_last, o_idx):
    torch.set_num_threads(1)
    mu, sd = scale_for('Local', sc, 'cna', j)
    s = {'cna': (cna[:, j] - mu) / sd}
    X, y = train_rows(s, fit_last, 1, FEATURES['CNA lags'])
    w = origin_windows(s, o_idx, FEATURES['CNA lags'])['cna']
    return np.stack([recursive(train(family, X, y, seed, 64), w) for seed in SEEDS]) * sd + mu


def fit_predict_neural(family, scope, panel, fit_end, origins, n_jobs=-1):
    """Returns (seed-mean forecasts [facility, origin, horizon], per-seed forecasts)."""
    dates = panel['cna'].index
    fit_last = int(dates.get_loc(pd.Timestamp(fit_end)))
    o_idx = dates.get_indexer(pd.DatetimeIndex(origins))
    cna = panel['cna'].to_numpy()
    nf = cna.shape[1]
    sc = scalers(panel, fit_end, ('cna',))
    if scope == 'Local':
        per = np.stack(Parallel(n_jobs=n_jobs)(delayed(_local)(j, family, cna, sc, fit_last, o_idx)
                                               for j in range(nf)), axis=1)  # [seed, facility, origin, h]
    else:
        mu, sd = scale_for(scope, sc, 'cna')
        mu_j = np.broadcast_to(mu, (nf,))
        sd_j = np.broadcast_to(sd, (nf,))
        series = [{'cna': (cna[:, j] - mu_j[j]) / sd_j[j]} for j in range(nf)]
        rows = [train_rows(s, fit_last, 1, FEATURES['CNA lags']) for s in series]
        X, y = np.concatenate([r[0] for r in rows]), np.concatenate([r[1] for r in rows])
        w = np.concatenate([origin_windows(s, o_idx, FEATURES['CNA lags'])['cna'] for s in series])
        torch.set_num_threads(8)
        per = np.stack([recursive(train(family, X, y, seed, 256), w).reshape(nf, len(o_idx), len(HORIZONS))
                        * sd_j[:, None, None] + mu_j[:, None, None] for seed in SEEDS])
    per = np.maximum(per, 0)
    return per.mean(0), per
