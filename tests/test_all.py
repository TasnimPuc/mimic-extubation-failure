"""End-to-end on synthetic MIMIC-IV + mimic-code-shaped tables with a planted signal (high RR / low GCS before
extubation -> failure). The real BigQuery SQL runs on DuckDB (sqlglot)."""
import duckdb
import numpy as np
import pandas as pd

from src import cohort, features
from src.bq import DuckDBSource
from src.config import Config
from src.store import LocalStore


def _tables(n=1500, seed=0):
    r = np.random.default_rng(seed)
    T0 = pd.Timestamp("2150-01-01")
    vent, stays, pts, adm, proc, inp, vs, vset, bg, gcs, chem, cbc, sofa, ch, vaso = ([] for _ in range(15))
    truth = {}
    for i in range(n):
        sid, hid, sub = 30_000_000 + i, 20_000_000 + i, 10_000_000 + i
        intime = T0 + pd.Timedelta(days=int(i))
        start = intime + pd.Timedelta(hours=2)
        dur = float(r.uniform(10, 200)) if i % 10 else 6.0                     # every 10th: too short
        ext = start + pd.Timedelta(hours=dur)
        risk = r.normal()
        fail = r.random() < 1 / (1 + np.exp(-(-2.2 + 1.5 * risk)))
        stays.append((sub, hid, sid, intime, intime + pd.Timedelta(days=20), r.choice(["MICU", "SICU", "CVICU"])))
        vent.append((sid, start, ext, "InvasiveVent"))
        vent.append((sid, ext, ext + pd.Timedelta(hours=10), "SupplementalOxygen"))
        if fail:
            rt = ext + pd.Timedelta(hours=float(r.uniform(2, 40)))
            vent.append((sid, rt, rt + pd.Timedelta(hours=30), "InvasiveVent"))
        if i % 37 == 0:
            vent.append((sid, ext - pd.Timedelta(hours=1), ext + pd.Timedelta(days=3), "Tracheostomy"))
        if i % 41 == 0:
            proc.append((sid, ext, 225468))
        death = None
        if i % 53 == 0:
            death = ext + pd.Timedelta(minutes=30)                                # died on the vent -> excluded
        elif i % 59 == 0 and not fail:
            death = ext + pd.Timedelta(hours=20)                                  # death without re-intubation
        pts.append((sub, r.choice(["F", "M"]), int(r.integers(25, 90)), 2150, None))
        adm.append((hid, sub, intime, death, r.choice(["EW EMER.", "URGENT", "SURGICAL SAME DAY ADMISSION"])))
        for h in range(30):
            t = ext - pd.Timedelta(hours=h + 0.5)
            vs.append((sid, t, 90 + 10 * risk + r.normal(0, 5), 18 + 4 * risk + r.normal(0, 2), 96 - risk + r.normal(0, 1),
                       75 + r.normal(0, 8), 37 + r.normal(0, .3)))
            if h % 2 == 0:
                vset.append((sid, t, 40 + 5 * risk, 5.0, 450 + r.normal(0, 40), 16 + 3 * risk, 7.5, 20.0))
            if h % 4 == 0:
                gcs.append((sid, t, float(np.clip(14 - 2 * risk + r.normal(), 3, 15)), 6.0))
        for h in (2, 10, 20):
            t = ext - pd.Timedelta(hours=h)
            bg.append((hid, t, "ART.", 7.40 - 0.03 * risk, 90.0, 40 + 3 * risk, 250 - 30 * risk, 1.2, 24.0))
        bg.append((hid, ext - pd.Timedelta(hours=1), "VEN.", 7.0, 30.0, 80.0, 50.0, 5.0, 20.0))   # venous: ignored
        for h in (6, 30):
            t = ext - pd.Timedelta(hours=h)
            chem.append((hid, t, 1.0, 20.0, 140.0, 4.0))
            cbc.append((hid, t, 10.0, 9.0, 200.0))
        sofa.append((sid, int(r.integers(0, 15))))
        ch.append((hid, int(r.integers(0, 10))))
        if r.random() < .3:
            vaso.append((sid, ext - pd.Timedelta(hours=10), ext - pd.Timedelta(hours=5)))
        if r.random() < .4:
            inp.append((sid, ext - pd.Timedelta(hours=8), ext - pd.Timedelta(hours=2), 222168))
        truth[sid] = fail
    D = lambda rows, cols: pd.DataFrame(rows, columns=cols)
    hosp = dict(patients=D(pts, ["subject_id", "gender", "anchor_age", "anchor_year", "dod"]),
                admissions=D(adm, ["hadm_id", "subject_id", "admittime", "deathtime", "admission_type"]))
    hosp["patients"]["dod"] = pd.to_datetime(hosp["patients"]["dod"]).dt.date
    hosp["admissions"]["deathtime"] = pd.to_datetime(hosp["admissions"]["deathtime"])
    icu = dict(icustays=D(stays, ["subject_id", "hadm_id", "stay_id", "intime", "outtime", "first_careunit"]),
               procedureevents=D(proc, ["stay_id", "starttime", "itemid"]),
               inputevents=D(inp, ["stay_id", "starttime", "endtime", "itemid"]))
    derived = dict(ventilation=D(vent, ["stay_id", "starttime", "endtime", "ventilation_status"]),
                   vitalsign=D(vs, ["stay_id", "charttime", "heart_rate", "resp_rate", "spo2", "mbp", "temperature"]),
                   ventilator_setting=D(vset, ["stay_id", "charttime", "fio2", "peep", "tidal_volume_observed",
                                               "respiratory_rate_total", "minute_volume", "plateau_pressure"]),
                   bg=D(bg, ["hadm_id", "charttime", "specimen", "ph", "po2", "pco2", "pao2fio2ratio", "lactate",
                             "bicarbonate"]),
                   gcs=D(gcs, ["stay_id", "charttime", "gcs", "gcs_motor"]),
                   chemistry=D(chem, ["hadm_id", "charttime", "creatinine", "bun", "sodium", "potassium"]),
                   complete_blood_count=D(cbc, ["hadm_id", "charttime", "hemoglobin", "wbc", "platelet"]),
                   first_day_sofa=D(sofa, ["stay_id", "sofa"]), charlson=D(ch, ["hadm_id", "charlson_comorbidity_index"]),
                   vasoactive_agent=D(vaso, ["stay_id", "starttime", "endtime"]))
    return {"hosp": hosp, "icu": icu, "derived": derived}, truth


def _source(store):
    con = duckdb.connect()
    tabs, _ = _tables()
    for schema, ts in tabs.items():
        con.execute(f"CREATE SCHEMA {schema}")
        for name, df in ts.items():
            con.register("tmp_df", df)
            con.execute(f"CREATE TABLE {schema}.{name} AS SELECT * FROM tmp_df")
            con.unregister("tmp_df")
    return DuckDBSource(con, {"hosp": "hosp", "icu": "icu", "derived": "derived"}, store)


def _cfg(tmp, work="o", **kw):
    base = dict(work_dir=str(tmp / work), cache_dir=str(tmp / f"cache_{work}"), local_store=str(tmp / "bucket"),
                epochs=4, patience=3, n_boot=20, xgb_rounds=200, device="cpu")
    base.update(kw)
    return Config(**base)


def test_cohort_sql_labels(tmp_path):
    cfg = _cfg(tmp_path)
    src = _source(LocalStore(cfg.local_store, cfg.gcs_prefix))
    c = src.df(cohort.cohort_sql(cfg))
    _, truth = _tables()
    ids = set(c.stay_id - 30_000_000)
    assert not any(i % 10 == 0 for i in ids)                          # short first episode
    assert not any(i % 37 == 0 or i % 41 == 0 or i % 53 == 0 for i in ids)   # trach / unplanned / died on vent
    assert c.stay_id.is_unique and len(c) > 1000
    assert all(c.reintubated.to_numpy() == np.array([truth[s] for s in c.stay_id]))
    assert c[c.stay_id.isin([30_000_000 + i for i in range(1500) if i % 59 == 0])].died_no_reint.sum() > 0
    vit = src.df(cohort.hourly_sql(cfg, cohort.HOURLY["vitals"], cfg.seq_hours))
    assert vit.h.between(0, cfg.seq_hours - 1).all()
    bgq = src.df(cohort.hourly_sql(cfg, cohort.HOURLY["bg"], cfg.seq_hours))
    assert (bgq.ph > 7.1).all()                                        # venous gas excluded


def test_pipeline_and_resume(tmp_path):
    from src.pipeline import run
    cfg = _cfg(tmp_path)
    s = run(cfg, source=_source(LocalStore(cfg.local_store, cfg.gcs_prefix)))
    r = pd.DataFrame(s["results"]).set_index("model")
    assert r.auroc.max() > 0.75                                       # planted signal is learnable
    assert {"Logistic regression", "XGBoost", "GRU + static", "Ensemble (XGB + GRU)"} <= set(r.index)
    assert (tmp_path / "o" / "model" / "extubation_gru.pth").exists()
    s2 = run(_cfg(tmp_path, "o2"), source=_source(LocalStore(cfg.local_store, cfg.gcs_prefix)))
    r2 = pd.DataFrame(s2["results"]).set_index("model")
    assert np.allclose(r.auroc, r2.auroc.loc[r.index])


def test_notebook_steps(tmp_path):
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "tools"))
    from nbsteps import exec_steps
    cfg = _cfg(tmp_path)
    ns = exec_steps(root / "src" / "pipeline.py", cfg, source=_source(LocalStore(cfg.local_store, cfg.gcs_prefix)))
    assert ns["result"]["extubations"] > 1000
