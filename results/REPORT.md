# Results — Extubation failure prediction (MIMIC-IV)

**Cohort:** first invasive-ventilation episode (≥ 24 h) of each adult ICU stay, from the mimic-code
`ventilation` concept, ending in extubation. Excluded: tracheostomy, unplanned extubation (procedureevents),
death on the ventilator. **Failure:** new invasive ventilation in the same admission within 48 h.
Death within 48 h without re-intubation: excluded (2,187 extubations).
**Features:** only data up to the moment of extubation. Hourly vitals, ventilator settings and GCS for
24 h; last arterial blood gas; last labs (48 h); SOFA day 1, Charlson, vasopressors (24 h),
sedative infusion (6 h), ventilation duration, ICU type.

11,497 extubations · failure rate 19.7% · split by patient.

## Data
| part | extubations | failures | failure_rate |
|---|---|---|---|
| train | 8,083 | 1,613 | 0.200 |
| val | 1,673 | 317 | 0.189 |
| test | 1,741 | 333 | 0.191 |

## Results (test set)
Threshold = best F1 on validation.

| model | n | failures | auroc | auroc_95ci | auprc | brier | ece | threshold | sensitivity | specificity | ppv | f1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Logistic regression | 1,741 | 333 | 0.730 | 0.697–0.758 | 0.420 | 0.137 | 0.031 | 0.249 | 0.502 | 0.795 | 0.366 | 0.423 |
| XGBoost | 1,741 | 333 | 0.749 | 0.719–0.777 | 0.440 | 0.134 | 0.032 | 0.209 | 0.649 | 0.738 | 0.369 | 0.471 |
| GRU + static | 1,741 | 333 | 0.752 | 0.723–0.780 | 0.450 | 0.135 | 0.044 | 0.280 | 0.565 | 0.785 | 0.383 | 0.456 |
| Ensemble (XGB + GRU) | 1,741 | 333 | 0.757 | 0.729–0.783 | 0.455 | 0.132 | 0.035 | 0.249 | 0.574 | 0.771 | 0.372 | 0.451 |

![ROC/PR](figures/roc_pr.png) ![calibration](figures/calibration.png)

## Subgroups (Ensemble (XGB + GRU))
| group | value | n | failures | auroc |
|---|---|---|---|---|
| careunit | Cardiac Vascular Intensive Care Unit (CVICU) | 230 | 36 | 0.807 |
| careunit | Coronary Care Unit (CCU) | 129 | 23 | 0.849 |
| careunit | Medical Intensive Care Unit (MICU) | 526 | 103 | 0.721 |
| careunit | Medical/Surgical Intensive Care Unit (MICU/SICU) | 243 | 45 | 0.740 |
| careunit | Surgical Intensive Care Unit (SICU) | 273 | 47 | 0.735 |
| careunit | Trauma SICU (TSICU) | 253 | 53 | 0.812 |
| vent_duration | 24–48 h | 682 | 92 | 0.728 |
| vent_duration | 2–7 d | 805 | 163 | 0.747 |
| vent_duration | > 7 d | 254 | 78 | 0.769 |

## What drives the prediction? (XGBoost TreeSHAP, test set)
| feature | mean_abs_shap | mean_shap_when_high |
|---|---|---|
| vaso_24h | 0.242 | 0.288 |
| peep_last | 0.170 | 0.389 |
| ext_hour_sin | 0.127 | 0.133 |
| log_icu_hours_before_ext | 0.121 | 0.106 |
| log_vent_hours | 0.119 | 0.100 |
| ext_hour_cos | 0.111 | 0.070 |
| peep_min | 0.111 | 0.153 |
| gcs_motor_last | 0.108 | – |
| hgb_last | 0.093 | -0.090 |
| bun_last | 0.085 | 0.063 |
| plt_last | 0.075 | 0.071 |
| spo2_min | 0.071 | -0.065 |
| gcs_motor_max | 0.060 | – |
| mbp_last | 0.055 | -0.065 |
| mbp_max | 0.051 | 0.051 |
| rr_max | 0.050 | 0.030 |
| fio2_last | 0.049 | 0.048 |
| hr_last | 0.044 | -0.026 |
| rr_last | 0.043 | 0.031 |
| creat_last | 0.042 | -0.037 |

![SHAP](figures/shap_importance.png)

---
Runtime 1.2 min. Aggregate results only; groups with fewer than 10 patients are hidden; no
patient-level data or model weights in this repo.
