"""Project-specific texts for tools/build_notebook.py."""
ACCELERATOR = "nvidiaTeslaT4"
PROBES = ["mimiciv_3_1_derived.ventilation", "mimiciv_derived.ventilation", "mimiciv_3_1_icu.icustays",
          "mimiciv_icu.icustays"]

INTRO = """# 🫁 Extubation Failure Predictor — MIMIC-IV (Kaggle)

Will a patient need **re-intubation within 48 h** of a planned extubation? The cohort comes from the **mimic-code
ventilation concept** (`derived.ventilation`), and the features use only data up to the moment of extubation.

**Before Run All**
1. Accelerator **GPU T4** (CPU also works; the data is small) · Internet **On**.
2. Add-ons → **Google Cloud Services** → attach the Google account with PhysioNet BigQuery access → tick
   **BigQuery** and **Cloud Storage**.
3. Set `project_id` in the Config cell. The `mimiciv_derived` (mimic-code) dataset must be visible in BigQuery.

**Resume:** query results (Parquet), the XGBoost model and the GRU checkpoints (model + optimizer + position inside
the epoch) are kept in a private bucket (`gs://<project_id>-mimic-ckpt/mimic-extubation-failure/`). If the session
stops, **Run All** again: BigQuery is skipped and training continues where it stopped.

Pipeline (~10–20 min): BigQuery cohort + hourly features → sequence + table → LogReg → XGBoost → GRU + static →
ensemble → evaluation, subgroups, TreeSHAP → report."""

CONFIG = """import sys
sys.path.insert(0, "/kaggle/working/repo")
from src.config import Config

cfg = Config(
    project_id="mimic-cxr-training",   # <-- your GCP project ID (billing + BigQuery); bucket is created automatically
    work_dir="/kaggle/working/extubation",
    min_vent_hours=24, failure_hours=48,
    death_handling="exclude",          # death < 48 h without re-intubation: "exclude" or "failure"
    epochs=60, patience=8,             # GRU
    run_name="main",                   # change to start a fresh set of checkpoints
)
cfg"""
