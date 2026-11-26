"""BigQuery (MIMIC-IV + mimic-code ventilation concept) -> extubation cohort -> hourly sequence + aggregate table ->
LogReg / XGBoost / GRU+static (resumable) / ensemble -> evaluation, subgroups, SHAP -> report + .pth (bucket only)."""
from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import cohort, features, models
from .bq import BigQuerySource, materialize, read
from .config import Config
from .metrics import (best_f1_threshold, binary, bootstrap_ci, md, plot_calibration, plot_roc_pr, suppress)
from .trainer import history

log = logging.getLogger("extubation")


def run(cfg: Config, source=None) -> dict:
    t0 = time.time()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    for noisy in ("google", "urllib3", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    out = Path(cfg.work_dir)
    for sub in ("figures", "model", "report", "tables"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    from .store import make_store
    store = make_store(cfg)
    src = source or BigQuerySource(cfg, store, cfg.datasets())
    device = torch.device(cfg.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    log.info("device: %s | bucket: %s", device, store.uri())

    # %% Cohort + features from BigQuery | Full MIMIC-IV: first invasive-ventilation episode (≥24 h) per ICU stay from the mimic-code `ventilation` concept, then hourly vitals / ventilator settings / blood gases / GCS for the 24 h before extubation and the last labs. Cached as Parquet in your bucket.
    # show: coh[["reintubated", "died_no_reint"]].agg(["sum", "mean"]).T
    coh = read(materialize(src, store, "ext_cohort", cohort.cohort_sql(cfg), cfg.cache_dir))
    hourly = {k: read(materialize(src, store, f"ext_{k}", cohort.hourly_sql(cfg, spec, cfg.seq_hours), cfg.cache_dir))
              for k, spec in cohort.HOURLY.items()}
    labs = {k: read(materialize(src, store, f"ext_{k}", cohort.hourly_sql(cfg, spec, cfg.lab_hours), cfg.cache_dir))
            for k, spec in cohort.LABS.items()}

    # %% Build sequence + table | Hourly sequence (time runs toward extubation, forward-filled, with an observed-mask) and an aggregate/static table. Split by patient 70/15/15.
    # show: features.summary(d)
    d = features.build(coh, hourly, labs, cfg)
    fp = hashlib.sha1(json.dumps([len(d.y), int(d.y.sum()), d.tab_cols, list(d.seq.shape), cfg.seed]).encode()).hexdigest()[:8]
    key = lambda name: f"ckpt/{cfg.run_name}-{fp}/{name}"
    va, te = d.idx("val"), d.idx("test")
    pv, pt = {}, {}

    # %% Logistic regression | L2 logistic regression on the aggregate table; C chosen on validation.
    # show: pd.Series({"chosen C (on validation)": lr.C})
    lr = models.train_logreg(d)
    pv["Logistic regression"], pt["Logistic regression"] = lr.predict_proba(d.tab[va])[:, 1], lr.predict_proba(d.tab[te])[:, 1]

    # %% XGBoost | Gradient boosting on the aggregate table (missing values kept as NaN); early stopping on validation.
    # show: pd.Series({"trees": xgb_model.num_boosted_rounds()})
    xgb_model = models.train_xgb(cfg, d, store, key("xgb"), device)
    pv["XGBoost"], pt["XGBoost"] = models.predict_xgb(xgb_model, d, va), models.predict_xgb(xgb_model, d, te)

    # %% GRU + static network (resumable) | The 24-hour sequence goes through a GRU, the table through an MLP. Model, optimizer and the position inside the epoch are saved to the bucket every few minutes.
    # show: history(st, "val_auroc")
    gru, st = models.train_gru(cfg, d, device, store, key("gru"))
    pv["GRU + static"], pt["GRU + static"] = models.predict_gru(gru, d, va, device), models.predict_gru(gru, d, te, device)
    pv["Ensemble (XGB + GRU)"] = (pv["XGBoost"] + pv["GRU + static"]) / 2
    pt["Ensemble (XGB + GRU)"] = (pt["XGBoost"] + pt["GRU + static"]) / 2

    # %% Evaluate | Test set, 95% bootstrap CIs. Threshold = best F1 on validation, then applied to test.
    # show: res
    rows = []
    for name in pt:
        thr = best_f1_threshold(d.y[va], pv[name])
        r = dict(model=name, **binary(d.y[te], pt[name], thr))
        lo, hi = bootstrap_ci(d.y[te], pt[name], n=cfg.n_boot, seed=cfg.seed)
        r["auroc_95ci"] = f"{lo:.3f}–{hi:.3f}" if lo == lo else "–"
        rows.append(r)
    res = pd.DataFrame(rows)[["model", "n", "n_pos", "auroc", "auroc_95ci", "auprc", "brier", "ece", "threshold",
                              "recall", "specificity", "precision", "f1"]].rename(columns={"n_pos": "failures",
                                                                                            "recall": "sensitivity",
                                                                                            "precision": "ppv"})
    res = suppress(res, ("n", "failures"))
    res.to_csv(out / "tables" / "results.csv", index=False)
    curves = {k: (d.y[te], v) for k, v in pt.items()}
    plot_roc_pr(curves, out / "figures" / "roc_pr.png", "failure")
    plot_calibration(curves, out / "figures" / "calibration.png")

    # %% Subgroups + explanation | Best model's AUROC by ICU type and ventilation duration (groups < 10 failures are hidden); XGBoost TreeSHAP importances.
    # show: sub
    # show: imp
    best = res.sort_values("auroc", ascending=False).model.iloc[0]
    sub_rows = []
    for col in ("careunit", "vent_duration"):
        g = d.meta[col].iloc[te].astype(str).to_numpy()
        for v in np.unique(g):
            m = g == v
            y, p = d.y[te][m], pt[best][m]
            if y.sum() >= 10 and (len(y) - y.sum()) >= 10:
                sub_rows.append(dict(group=col, value=v, n=int(m.sum()), failures=int(y.sum()),
                                     auroc=binary(y, p)["auroc"]))
    sub = pd.DataFrame(sub_rows)
    sub.to_csv(out / "tables" / "subgroups.csv", index=False)
    imp = models.shap_importance(xgb_model, d, te)
    imp.to_csv(out / "tables" / "shap_importance.csv", index=False)
    _plot_imp(imp, out / "figures" / "shap_importance.png")

    # %% Export + report | `.pth` / XGBoost model go to /kaggle/working and your private bucket only (PhysioNet DUA). The report has aggregate numbers only.
    # show: pd.Series(summary["models"])
    md_dir = out / "model"
    torch.save({"state_dict": gru.state_dict(), "seq_vars": features.SEQ, "tab_cols": d.tab_cols,
                "d_seq": d.seq.shape[2], "d_tab": d.tab.shape[1], "gru_hidden": cfg.gru_hidden,
                "static_hidden": cfg.static_hidden, "dropout": cfg.dropout,
                "threshold": best_f1_threshold(d.y[va], pv["GRU + static"]),
                "label": f"re-intubation within {cfg.failure_hours} h"}, md_dir / "extubation_gru.pth")
    xgb_model.save_model(str(md_dir / "extubation_xgb.ubj"))
    summary = dict(extubations=len(d.y), failure_rate=float(d.y.mean()), split=features.summary(d).to_dict("records"),
                   excluded_death_no_reint=int(((coh.died_no_reint == 1) & (coh.reintubated == 0)).sum())
                   if cfg.death_handling == "exclude" else 0,
                   best_model=best, gru_best_epoch=st.best_epoch, results=res.to_dict("records"),
                   runtime_min=round((time.time() - t0) / 60, 1), config=cfg.to_dict(),
                   models={f: str(md_dir / f) for f in ("extubation_gru.pth", "extubation_xgb.ubj")})
    (out / "metrics.json").write_text(json.dumps(summary, indent=1, default=float))
    from .report import build as build_report
    build_report(out, res, sub, imp, summary)
    store.put_dir(out / "report", f"runs/{cfg.run_name}/report")
    store.put_dir(md_dir, f"runs/{cfg.run_name}/model")
    log.info("DONE in %.1f min", summary["runtime_min"])
    return summary


def _plot_imp(imp, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not len(imp):
        return
    t = imp.iloc[::-1]
    col = ["#E45756" if (v == v and v > 0) else "#4C78A8" for v in t.mean_shap_when_high]
    fig, ax = plt.subplots(figsize=(6.5, 0.3 * len(t) + 1.2))
    ax.barh(t.feature, t.mean_abs_shap, color=col)
    ax.set(xlabel="mean |SHAP| (log-odds), test set", title="XGBoost: what drives predicted failure\n"
                                                           "(red = high values raise risk, blue = lower it)")
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(alpha=.3, axis="x")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
