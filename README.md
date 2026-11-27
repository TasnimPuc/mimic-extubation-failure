# Extubation Failure Predictor — MIMIC-IV 🫁

![repo health](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/TasnimPuc/bd-rooftop-solar-calculator/main/.github/health/badge.json)

Failed extubation (re-intubation soon after the breathing tube is removed) is linked to longer ICU stays and higher
mortality. This repo predicts, **at the moment of a planned extubation**, whether the patient will need
**re-intubation within 48 h**. It uses the full MIMIC-IV ICU cohort on BigQuery and the **mimic-code ventilation
concept**, so the label comes from validated ventilation episodes and not from ad-hoc item IDs.

## Cohort and label
- **Extubation:** end of the first invasive-ventilation episode (`ventilation_status = 'InvasiveVent'`, ≥ 24 h) of
  each adult ICU stay (`derived.ventilation`).
- **Failure:** a new invasive episode in the same hospital admission within 48 h (any ICU stay, so ICU readmissions
  are caught).
- **Excluded:** tracheostomy around the episode, unplanned extubation (procedureevents 225468/225477 within ±2 h) and
  death on the ventilator. Death within 48 h without re-intubation (often comfort care) is excluded by default, or can
  be counted as failure (`death_handling`).
- **Split:** by patient, 70/15/15.

## Features (nothing after extubation)
- **Hourly sequence, last 24 h:** heart rate, respiratory rate, SpO₂, MAP, temperature, FiO₂, PEEP, tidal volume, total
  RR, minute ventilation and GCS. Forward-filled, with an "observed" mask.
- **Aggregates:** last/mean/min/max/count per variable, RSBI, last arterial blood gas (pH, PaO₂, PaCO₂, P/F, lactate,
  HCO₃) and last labs within 48 h (creatinine, BUN, Na, K, Hb, WBC, platelets).
- **Context:** age, sex, ventilation duration, ICU hours before extubation, SOFA day 1, Charlson, vasopressors (24 h),
  sedative infusion (6 h), hour of day, ICU type and admission type.

## Models
Logistic regression · XGBoost (with TreeSHAP importances) · **GRU + static network** (PyTorch) · XGBoost+GRU ensemble.
Reported metrics: AUROC with bootstrap 95% CI, AUPRC, Brier score, ECE and calibration curves. The report also gives
sensitivity, specificity and PPV at the threshold chosen on validation, plus subgroups by ICU type and ventilation duration.

## Run on Kaggle (~10–20 min)
1. Import `notebooks/kaggle_run.ipynb`. Set Accelerator **GPU T4** (optional) and Internet **On**.
2. Add-ons → **Google Cloud Services**: attach the account that has PhysioNet BigQuery access and tick **BigQuery** +
   **Cloud Storage**. The `mimiciv_derived` dataset (mimic-code concepts) must be visible.
3. Set `project_id` in the Config cell, then **Run All**. At the end, unzip `results_for_github.zip` here as `results/`.

### Fast and resumable
- **BigQuery runs once.** The cohort and hourly feature tables are exported as Parquet into a private, auto-created
  bucket (`gs://<project_id>-mimic-ckpt/mimic-extubation-failure/`). Later sessions only download them.
- **Training continues where it stopped.** The GRU saves model, optimizer, RNG and the *position inside the epoch*
  every few minutes. The XGBoost model is cached. Run All again in a new session to continue.

## Outputs
`results/REPORT.md` (tables, ROC/PR, calibration, subgroups, SHAP). `extubation_gru.pth` (with its threshold) and
`extubation_xgb.ubj` are written to `/kaggle/working/extubation/model/` and your bucket. **They are not published
here.**

## Local tests / CI
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt
python -m pytest -q            # synthetic MIMIC-IV + mimic-code tables: real SQL on DuckDB, label logic,
                               # exclusions, all models, resume, report
python tools/build_notebook.py # regenerate the Kaggle notebook after editing src/
```

## Data, privacy and licence
- **MIMIC-IV:** Johnson A. et al., *Scientific Data* 10, 1 (2023). **mimic-code:** Johnson A. et al., *JAMIA* 25(1),
  2018. This is credentialed PhysioNet data: you need your own credentialing, CITI training and a signed DUA.
- This repository contains **code and aggregate results only**. Groups with fewer than 10 patients are hidden. No
  data is sent to any online LLM API.
- Code: MIT licence.

**Limitation:** this is a single-centre retrospective study. The ventilation episodes come from charted data, so
their timing is approximate (± charting interval). External validation, for example on eICU, would be needed before
any clinical use.
