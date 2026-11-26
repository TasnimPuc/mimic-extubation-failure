"""LogReg, XGBoost (with TreeSHAP importances) and a GRU + static network (PyTorch, resumable)."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from .trainer import Checkpointer, TensorBatches, fit

log = logging.getLogger(__name__)


class GRUNet(nn.Module):
    def __init__(self, d_seq, d_tab, gru_hidden=64, static_hidden=64, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(d_seq, gru_hidden, batch_first=True) if d_seq else None
        self.tab = nn.Sequential(nn.Linear(d_tab, static_hidden), nn.ReLU(), nn.Dropout(dropout))
        self.head = nn.Sequential(nn.Linear(static_hidden + (gru_hidden if d_seq else 0), 64), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, seq, tab):
        z = [self.tab(tab)]
        if self.gru is not None:
            z.append(self.gru(seq)[1][-1])
        return self.head(torch.cat(z, -1)).squeeze(-1)


@torch.no_grad()
def predict_gru(model, d, idx, device, bs=4096):
    model.eval()
    out = []
    for s in range(0, len(idx), bs):
        i = idx[s:s + bs]
        out.append(torch.sigmoid(model(torch.tensor(d.seq[i], device=device),
                                       torch.tensor(d.tab[i], device=device))).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def train_gru(cfg, d, device, store, key):
    torch.manual_seed(cfg.seed)
    model = GRUNet(d.seq.shape[2], d.tab.shape[1], cfg.gru_hidden, cfg.static_hidden, cfg.dropout).to(device)
    tr, va = d.idx("train"), d.idx("val")
    batches = TensorBatches({"seq": d.seq[tr], "tab": d.tab[tr], "y": d.y[tr]}, cfg.batch_size, cfg.seed, device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)

    def loss_fn(m, b):
        return F.binary_cross_entropy_with_logits(m(b["seq"], b["tab"]), b["y"])

    def evaluate(m):
        p = predict_gru(m, d, va, device)
        y = d.y[va]
        return {"val_auroc": roc_auc_score(y, p) if 0 < y.sum() < len(y) else float("nan")}
    return fit(model, opt, epochs=cfg.epochs, batches=batches, loss_fn=loss_fn, evaluate=evaluate,
               ckpt=Checkpointer(store, key, f"{cfg.work_dir}/ckpt/gru"), metric="val_auroc", patience=cfg.patience,
               ckpt_every_min=cfg.ckpt_every_min, log_every=0)


def train_logreg(d):
    """L2 logistic regression; C chosen on the validation set."""
    from sklearn.linear_model import LogisticRegression
    tr, va = d.idx("train"), d.idx("val")
    best = (-1.0, None)
    for C in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0):
        m = LogisticRegression(C=C, max_iter=5000).fit(d.tab[tr], d.y[tr])
        auc = roc_auc_score(d.y[va], m.predict_proba(d.tab[va])[:, 1]) if 0 < d.y[va].sum() < len(va) else 0.0
        if auc > best[0]:
            best = (auc, m)
    return best[1]


def train_xgb(cfg, d, store, key, device):
    """Small data -> trains in seconds; the finished booster is cached in the bucket."""
    import xgboost as xgb
    f = Path(cfg.work_dir) / "ckpt" / "xgb.ubj"
    f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists() and store is not None:
        store.get(f"{key}/xgb.ubj", f)
    if f.exists():
        log.info("[xgb] finished model loaded from bucket")
        return xgb.Booster(model_file=str(f))
    tr, va = d.idx("train"), d.idx("val")
    X = d.tab_raw.to_numpy(np.float32)
    dtr = xgb.DMatrix(X[tr], label=d.y[tr], feature_names=list(d.tab_raw.columns))
    dva = xgb.DMatrix(X[va], label=d.y[va], feature_names=list(d.tab_raw.columns))
    params = dict(objective="binary:logistic", eval_metric="auc", max_depth=cfg.xgb_depth, eta=cfg.xgb_lr,
                  subsample=0.8, colsample_bytree=0.6, min_child_weight=5, seed=cfg.seed, tree_method="hist",
                  device="cuda" if device.type == "cuda" else "cpu")
    b = xgb.train(params, dtr, cfg.xgb_rounds, evals=[(dva, "val")], early_stopping_rounds=100, verbose_eval=False)
    b = b[: b.best_iteration + 1]
    b.save_model(str(f))
    if store is not None:
        store.put(f, f"{key}/xgb.ubj")
    return b


def predict_xgb(b, d, idx):
    import xgboost as xgb
    return b.predict(xgb.DMatrix(d.tab_raw.to_numpy(np.float32)[idx], feature_names=list(d.tab_raw.columns)))


def shap_importance(b, d, idx, top=20) -> pd.DataFrame:
    """Mean |TreeSHAP| per feature on the test set (xgboost's built-in pred_contribs)."""
    import xgboost as xgb
    c = b.predict(xgb.DMatrix(d.tab_raw.to_numpy(np.float32)[idx], feature_names=list(d.tab_raw.columns)),
                  pred_contribs=True)[:, :-1]
    imp = pd.DataFrame({"feature": d.tab_raw.columns, "mean_abs_shap": np.abs(c).mean(0),
                        "mean_shap_when_high": [np.nan] * c.shape[1]})
    X = d.tab_raw.to_numpy(float)[idx]
    for j in range(c.shape[1]):                      # direction: SHAP of rows above the feature's median
        x = X[:, j]
        ok = ~np.isnan(x)
        if ok.sum() > 20:
            hi = ok & (x > np.nanmedian(x))
            imp.loc[j, "mean_shap_when_high"] = c[hi, j].mean() if hi.any() else np.nan
    return imp.sort_values("mean_abs_shap", ascending=False).head(top).reset_index(drop=True)
