from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from .metrics import md


def build(out: Path, res, sub, imp, s: dict) -> str:
    rep = out / "report"
    (rep / "figures").mkdir(parents=True, exist_ok=True)
    for f in (out / "figures").glob("*.png"):
        shutil.copy(f, rep / "figures" / f.name)
    for f in (out / "tables").glob("*.csv"):
        shutil.copy(f, rep / f.name)
    c = s["config"]
    death = ("excluded (" + f"{s['excluded_death_no_reint']:,}" + " extubations)") if c["death_handling"] == "exclude" \
        else "counted as failure"
    text = f"""# Results — Extubation failure prediction (MIMIC-IV)

**Cohort:** first invasive-ventilation episode (≥ {c['min_vent_hours']:.0f} h) of each adult ICU stay, from the mimic-code
`ventilation` concept, ending in extubation. Excluded: tracheostomy, unplanned extubation (procedureevents),
death on the ventilator. **Failure:** new invasive ventilation in the same admission within {c['failure_hours']} h.
Death within {c['failure_hours']} h without re-intubation: {death}.
**Features:** only data up to the moment of extubation. Hourly vitals, ventilator settings and GCS for
{c['seq_hours']} h; last arterial blood gas; last labs ({c['lab_hours']} h); SOFA day 1, Charlson, vasopressors (24 h),
sedative infusion (6 h), ventilation duration, ICU type.

{s['extubations']:,} extubations · failure rate {s['failure_rate']:.1%} · split by patient.

## Data
{md(pd.DataFrame(s['split']))}

## Results (test set)
Threshold = best F1 on validation.

{md(res)}

![ROC/PR](figures/roc_pr.png) ![calibration](figures/calibration.png)

## Subgroups ({s['best_model']})
{md(sub) if len(sub) else '–'}

## What drives the prediction? (XGBoost TreeSHAP, test set)
{md(imp)}

![SHAP](figures/shap_importance.png)

---
Runtime {s['runtime_min']} min. Aggregate results only; groups with fewer than 10 patients are hidden; no
patient-level data or model weights in this repo.
"""
    (rep / "REPORT.md").write_text(text, encoding="utf-8")
    return text
