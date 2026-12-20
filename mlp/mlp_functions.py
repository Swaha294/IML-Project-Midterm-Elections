import sys
import itertools
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LinearRegression
from scipy.stats import norm

sys.path.append("../")
from mlp_data_prepare import df_results, elec, data_path, train_vars, response_var  # noqa: E402

FEATS = list(train_vars)  # pvi_hist, pct_white_noncollege, dem_to_rep_receipts, log_foreign_born, is_incumbent
MIDTERMS = {2014, 2018, 2022}
CLIP_RECEIPTS = 5.0

# --------------------------------------------------------------------------
# 2. MODEL
# --------------------------------------------------------------------------
class SkipMLP(nn.Module):
    """Linear baseline (captures PVI etc.) + small nonlinear correction."""

    def __init__(self, d, hidden=16, dropout=0.1):
        super().__init__()
        self.lin = nn.Linear(d, 1)
        self.mlp = nn.Sequential(
            nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.lin(x) + self.mlp(x)


def fit_one(X, y, hidden=16, dropout=0.1, wd=1e-2, lr=3e-3, epochs=100,
            batch=64, seed=0, boot=True):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(X), len(X)) if boot else np.arange(len(X))
    Xt = torch.tensor(X[idx], dtype=torch.float32)
    yt = torch.tensor(y[idx], dtype=torch.float32).reshape(-1, 1)
    loader = DataLoader(TensorDataset(Xt, yt), batch_size=batch, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    model = SkipMLP(X.shape[1], hidden, dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.L1Loss()          # competition metric is MAE
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
        sched.step()
    return model.eval()


def fit_ensemble(df, resp = response_var, n=10, **hp):
    sc = StandardScaler().fit(df[FEATS].values)
    X, y = sc.transform(df[FEATS].values), df[resp].values
    return sc, [fit_one(X, y, seed=s, **hp) for s in range(n)]


def predict_ensemble(sc, models, df):
    X = torch.tensor(sc.transform(df[FEATS].values), dtype=torch.float32)
    with torch.no_grad():
        P = np.stack([m(X).numpy().ravel() for m in models])
    return P.mean(0), P.std(0)

def prep(df):
    d = df.copy()
    d["is_incumbent"] = d["is_incumbent"].astype(float)            # -1 / 0 / 1, numeric
    d["dem_to_rep_receipts"] = d["dem_to_rep_receipts"].clip(-CLIP_RECEIPTS, CLIP_RECEIPTS)
    return d


# --------------------------------------------------------------------------
# 3. LEAVE-ONE-YEAR-OUT CV
# --------------------------------------------------------------------------
def loyo_mlp(df, hp, n_models=2):
    oof = pd.Series(np.nan, index=df.index)
    for yr in sorted(df["year"].unique()):
        trn, tst = df[df["year"] != yr], df[df["year"] == yr]
        sc, ms = fit_ensemble(trn, n=n_models, **hp)
        oof[tst.index] = predict_ensemble(sc, ms, tst)[0]
    return oof


def loyo_linear(df, model, cols, resp = response_var):
    oof = pd.Series(np.nan, index=df.index)
    for yr in sorted(df["year"].unique()):
        trn, tst = df[df["year"] != yr], df[df["year"] == yr]
        sc = StandardScaler().fit(trn[cols])
        m = model.fit(sc.transform(trn[cols]), trn[resp])
        oof[tst.index] = m.predict(sc.transform(tst[cols]))
    return oof


def report(name, oof, df, resp = response_var,):
    err = (df[resp] - oof).abs()
    mid = err[df["year"].isin(MIDTERMS)].mean()
    print(f"{name:<38} MAE all = {err.mean():.4f} | midterms = {mid:.4f}")
    return err.mean()

# --------------------------------------------------------------------------
# 2. MODEL
# --------------------------------------------------------------------------
class SkipMLP(nn.Module):
    """Linear baseline (captures PVI etc.) + small nonlinear correction."""

    def __init__(self, d, hidden=16, dropout=0.1):
        super().__init__()
        self.lin = nn.Linear(d, 1)
        self.mlp = nn.Sequential(
            nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1)
        )

    def forward(self, x):
        return self.lin(x) + self.mlp(x)


def fit_one(X, y, hidden=16, dropout=0.1, wd=1e-2, lr=3e-3, epochs=100,
            batch=64, seed=0, boot=True):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(X), len(X)) if boot else np.arange(len(X))
    Xt = torch.tensor(X[idx], dtype=torch.float32)
    yt = torch.tensor(y[idx], dtype=torch.float32).reshape(-1, 1)
    loader = DataLoader(TensorDataset(Xt, yt), batch_size=batch, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    model = SkipMLP(X.shape[1], hidden, dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.L1Loss()          # competition metric is MAE
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
        sched.step()
    return model.eval()


def fit_ensemble(df, resp = response_var, n=10, **hp):
    sc = StandardScaler().fit(df[FEATS].values)
    X, y = sc.transform(df[FEATS].values), df[resp].values
    return sc, [fit_one(X, y, seed=s, **hp) for s in range(n)]


def predict_ensemble(sc, models, df):
    X = torch.tensor(sc.transform(df[FEATS].values), dtype=torch.float32)
    with torch.no_grad():
        P = np.stack([m(X).numpy().ravel() for m in models])
    return P.mean(0), P.std(0)