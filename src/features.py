"""Hourly sequence (last 24 h before extubation) + aggregate/static table, split by patient."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

SEQ = ["hr", "rr", "spo2", "mbp", "temp", "fio2", "peep", "tv", "rr_total", "mv", "gcs"]
RANGES = {"hr": (20, 250), "rr": (2, 70), "spo2": (50, 100), "mbp": (20, 200), "temp": (30, 43), "fio2": (21, 100),
          "peep": (0, 30), "tv": (50, 1500), "rr_total": (2, 70), "mv": (0.5, 40), "pplat": (5, 60), "gcs": (3, 15),
          "gcs_motor": (1, 6), "ph": (6.8, 7.8), "po2": (20, 600), "pco2": (10, 150), "pf_ratio": (20, 700),
          "lactate": (0.2, 30), "hco3": (5, 60), "creat": (0.1, 20), "bun": (1, 250), "sodium": (100, 180),
          "potassium": (1.5, 9), "hgb": (3, 25), "wbc": (0.1, 200), "plt": (1, 2000)}


@dataclass
class Data:
    y: np.ndarray
    part: np.ndarray            # train / val / test
    seq: np.ndarray             # [n, T, 2V] standardised values + observed mask (time runs toward extubation)
    tab: np.ndarray             # [n, F] imputed + standardised (LogReg / GRU static branch)
    tab_raw: pd.DataFrame       # [n, F'] with NaN (XGBoost)
    tab_cols: list
    meta: pd.DataFrame          # careunit, vent hours (subgroups)

    def idx(self, part):
        return np.flatnonzero(self.part == part)


def _cube(long: pd.DataFrame, stays: np.ndarray, hours: int, cols) -> dict:
    """long rows (stay_id, h, vars) -> {var: [n_stays, hours]} with time index t = hours-1-h (last = just before ext)."""
    pos = pd.Series(np.arange(len(stays)), index=stays)
    long = long[long.stay_id.isin(pos.index) & long.h.between(0, hours - 1)]
    i, t = pos[long.stay_id].to_numpy(), hours - 1 - long.h.to_numpy().astype(int)
    out = {}
    for c in cols:
        a = np.full((len(stays), hours), np.nan)
        v = pd.to_numeric(long[c], errors="coerce").to_numpy(float)
        if c in RANGES:
            lo, hi = RANGES[c]
            v = np.where((v >= lo) & (v <= hi), v, np.nan)
        a[i, t] = v
        out[c] = a
    return out


def _last(a):
    ok = ~np.isnan(a)
    j = np.where(ok.any(1), a.shape[1] - 1 - np.argmax(ok[:, ::-1], 1), 0)
    v = a[np.arange(len(a)), j]
    return np.where(ok.any(1), v, np.nan)


def _hash01(s: pd.Series, seed) -> np.ndarray:
    return (pd.util.hash_pandas_object(s.astype(str) + f"|{seed}", index=False).to_numpy() % 10_000) / 10_000


def build(coh: pd.DataFrame, hourly: dict, labs: dict, cfg) -> Data:
    c = coh.drop_duplicates("stay_id").copy()
    if cfg.death_handling == "failure":
        c["y"] = ((c.reintubated == 1) | (c.died_no_reint == 1)).astype(int)
    else:
        c = c[~((c.died_no_reint == 1) & (c.reintubated == 0))]
        c["y"] = c.reintubated.astype(int)
    c = c.reset_index(drop=True)
    stays = c.stay_id.to_numpy()
    H = cfg.seq_hours
    cube = {}
    for name, long in hourly.items():
        cube.update(_cube(long, stays, H, [k for k in long.columns if k not in ("stay_id", "h")]))
    lab = {}
    for name, long in labs.items():
        lab.update(_cube(long, stays, cfg.lab_hours, [k for k in long.columns if k not in ("stay_id", "h")]))

    u = _hash01(c.subject_id, cfg.seed)
    a, b = cfg.split[0], cfg.split[0] + cfg.split[1]
    part = np.where(u < a, "train", np.where(u < b, "val", "test"))
    tr = part == "train"

    # ---------------- aggregate + static table
    f = {"age": c.age.clip(18, 100), "female": c.female,
         "log_vent_hours": np.log1p(c.vent_hours.clip(0, 24 * 60)),
         "log_icu_hours_before_ext": np.log1p(c.icu_hours_before_ext.clip(0, 24 * 90)),
         "sofa_day1": c.sofa, "charlson": c.charlson, "vaso_24h": c.vaso_24h, "sedation_6h": c.sedation_6h,
         "ext_hour_sin": np.sin(2 * np.pi * c.ext_hour / 24), "ext_hour_cos": np.cos(2 * np.pi * c.ext_hour / 24)}
    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)          # all-NaN rows -> NaN is intended
        for k, arr in cube.items():
            f[f"{k}_last"], f[f"{k}_mean"] = _last(arr), np.nanmean(arr, 1)
            f[f"{k}_min"], f[f"{k}_max"] = np.nanmin(arr, 1), np.nanmax(arr, 1)
            f[f"{k}_n"] = (~np.isnan(arr)).sum(1)
    if "rr_total" in cube and "tv" in cube:
        f["rsbi_last"] = f["rr_total_last"] / (f["tv_last"] / 1000)
    for k, arr in lab.items():
        f[f"{k}_last"] = _last(arr)
    for col, k in (("first_careunit", 8), ("admission_type", 5)):
        v = c[col].fillna("unknown")
        top = v[tr].value_counts().index[:k]
        for t in top[1:]:                                    # first = reference
            f[f"{col}={t}"] = (v == t).astype(float)
    T = pd.DataFrame({k: np.asarray(v, float) for k, v in f.items()}, index=c.index)
    T = T.astype(float).replace([np.inf, -np.inf], np.nan)
    keep = [x for x in T if T.loc[tr, x].notna().sum() > 0 and T.loc[tr, x].nunique(dropna=True) > 1]
    T = T[keep]
    med = T[tr].median()
    miss = T[tr].isna().mean()
    flags = T.loc[:, miss[miss > 0.05].index].isna().astype(float).add_suffix("_missing")
    Z = T.fillna(med)
    mu, sd = Z[tr].mean(), Z[tr].std().replace(0, 1)
    Z = pd.concat([((Z - mu) / sd).clip(-6, 6), flags], axis=1)

    # ---------------- sequence: forward-fill in time, then train median; + observed mask
    vs = [k for k in SEQ if k in cube]
    vals, mask = [], []
    for k in vs:
        arr = cube[k]
        m = ~np.isnan(arr)
        f = pd.DataFrame(arr).ffill(axis=1).to_numpy()
        trv = arr[tr][~np.isnan(arr[tr])]
        med_k, mu_k = (np.median(trv), trv.mean()) if len(trv) else (0.0, 0.0)
        sd_k = trv.std() if len(trv) > 1 and trv.std() > 0 else 1.0
        f = np.where(np.isnan(f), med_k, f)
        vals.append(np.clip((f - mu_k) / sd_k, -6, 6))
        mask.append(m.astype(float))
    seq = np.stack(vals + mask, -1).astype(np.float32) if vs else np.zeros((len(c), H, 0), np.float32)
    meta = pd.DataFrame({"careunit": c.first_careunit.fillna("unknown"),
                         "vent_duration": pd.cut(c.vent_hours, [0, 48, 168, np.inf], labels=["24–48 h", "2–7 d", "> 7 d"])})
    log.info("extubations: %d, failure %.1f%%, seq %s, table %d cols", len(c), 100 * c.y.mean(), seq.shape, Z.shape[1])
    return Data(y=c.y.to_numpy(np.float32), part=part, seq=seq, tab=Z.to_numpy(np.float32), tab_raw=T,
                tab_cols=list(Z.columns), meta=meta)


def summary(d: Data) -> pd.DataFrame:
    return pd.DataFrame([dict(part=p, extubations=int((d.part == p).sum()), failures=int(d.y[d.part == p].sum()),
                              failure_rate=float(d.y[d.part == p].mean())) for p in ("train", "val", "test")])
