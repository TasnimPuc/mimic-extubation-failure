"""Cohort + feature queries (BigQuery SQL on MIMIC-IV + mimic-code derived concepts).

Extubation = end of the FIRST invasive-ventilation episode of an ICU stay (`derived.ventilation`,
status 'InvasiveVent') lasting >= min_vent_hours. Failure = a new invasive episode in the same hospital admission
within `failure_hours`. Excluded: tracheostomy around the episode, unplanned extubation (procedureevents 225468 /
225477 within ±2 h), death on the ventilator (death <= extubation + 1 h), age < 18.
All feature windows end AT extubation time, so nothing after extubation is used.
"""
from __future__ import annotations

SEDATIVES = (222168, 221668, 221744, 225942, 229420, 225150, 221712, 221385)   # propofol, midazolam, fentanyl x2,
#                                                                                  dexmedetomidine x2, ketamine, lorazepam
HOURLY = {   # name: (derived table, join key, extra filter, {feature: column})
    "vitals": ("vitalsign", "stay_id", "", {"hr": "heart_rate", "rr": "resp_rate", "spo2": "spo2", "mbp": "mbp",
                                             "temp": "temperature"}),
    "vent": ("ventilator_setting", "stay_id", "", {"fio2": "fio2", "peep": "peep", "tv": "tidal_volume_observed",
                                                   "rr_total": "respiratory_rate_total", "mv": "minute_volume",
                                                   "pplat": "plateau_pressure"}),
    "bg": ("bg", "hadm_id", "AND x.specimen = 'ART.'", {"ph": "ph", "po2": "po2", "pco2": "pco2",
                                                        "pf_ratio": "pao2fio2ratio", "lactate": "lactate",
                                                        "hco3": "bicarbonate"}),
    "gcs": ("gcs", "stay_id", "", {"gcs": "gcs", "gcs_motor": "gcs_motor"}),
}
LABS = {
    "chem": ("chemistry", "hadm_id", "", {"creat": "creatinine", "bun": "bun", "sodium": "sodium",
                                          "potassium": "potassium"}),
    "cbc": ("complete_blood_count", "hadm_id", "", {"hgb": "hemoglobin", "wbc": "wbc", "plt": "platelet"}),
}


def _coh(cfg) -> str:
    fh = cfg.failure_hours
    return f"""
WITH v AS (
  SELECT ie.subject_id, ie.hadm_id, ie.stay_id, ie.intime, ie.first_careunit, x.starttime, x.endtime,
         x.ventilation_status
  FROM {{derived}}.ventilation x JOIN {{icu}}.icustays ie ON ie.stay_id = x.stay_id
), inv AS (
  SELECT v.*, ROW_NUMBER() OVER (PARTITION BY stay_id ORDER BY starttime) AS ep
  FROM v WHERE ventilation_status = 'InvasiveVent'
), ext AS (
  SELECT subject_id, hadm_id, stay_id, intime, first_careunit, starttime AS vent_start, endtime AS ext_time
  FROM inv
  WHERE ep = 1 AND DATETIME_DIFF(endtime, starttime, MINUTE) >= {int(cfg.min_vent_hours * 60)}
), nxt AS (
  SELECT e.stay_id, MIN(i.starttime) AS reint_time
  FROM ext e JOIN v i ON i.hadm_id = e.hadm_id AND i.ventilation_status = 'InvasiveVent' AND i.starttime > e.ext_time
  GROUP BY e.stay_id
), trach AS (
  SELECT DISTINCT e.stay_id
  FROM ext e JOIN v t ON t.hadm_id = e.hadm_id AND t.ventilation_status = 'Tracheostomy'
   AND t.starttime <= DATETIME_ADD(e.ext_time, INTERVAL {fh} HOUR) AND t.endtime >= e.vent_start
), unpl AS (
  SELECT DISTINCT e.stay_id
  FROM ext e JOIN {{icu}}.procedureevents p ON p.stay_id = e.stay_id AND p.itemid IN (225468, 225477)
   AND p.starttime >= DATETIME_SUB(e.ext_time, INTERVAL 2 HOUR) AND p.starttime <= DATETIME_ADD(e.ext_time, INTERVAL 2 HOUR)
), coh AS (
  SELECT e.*, n.reint_time, COALESCE(a.deathtime, CAST(pt.dod AS DATETIME)) AS death_time,
    pt.anchor_age + EXTRACT(YEAR FROM e.ext_time) - pt.anchor_year AS age,
    IF(pt.gender = 'F', 1, 0) AS female, a.admission_type
  FROM ext e
  JOIN {{hosp}}.patients pt ON pt.subject_id = e.subject_id
  JOIN {{hosp}}.admissions a ON a.hadm_id = e.hadm_id
  LEFT JOIN nxt n ON n.stay_id = e.stay_id
  WHERE e.stay_id NOT IN (SELECT stay_id FROM trach) AND e.stay_id NOT IN (SELECT stay_id FROM unpl)
    AND pt.anchor_age + EXTRACT(YEAR FROM e.ext_time) - pt.anchor_year >= {cfg.min_age}
    AND (COALESCE(a.deathtime, CAST(pt.dod AS DATETIME)) IS NULL
         OR COALESCE(a.deathtime, CAST(pt.dod AS DATETIME)) > DATETIME_ADD(e.ext_time, INTERVAL 1 HOUR))
)"""


def cohort_sql(cfg) -> str:
    fh = cfg.failure_hours
    sed = ", ".join(map(str, SEDATIVES))
    return _coh(cfg) + f"""
, va AS (
  SELECT c.stay_id, 1 AS vaso
  FROM coh c JOIN {{derived}}.vasoactive_agent x ON x.stay_id = c.stay_id
   AND x.starttime < c.ext_time AND x.endtime > DATETIME_SUB(c.ext_time, INTERVAL 24 HOUR)
  GROUP BY 1
), se AS (
  SELECT c.stay_id, 1 AS sed
  FROM coh c JOIN {{icu}}.inputevents x ON x.stay_id = c.stay_id AND x.itemid IN ({sed})
   AND x.starttime < c.ext_time AND x.endtime > DATETIME_SUB(c.ext_time, INTERVAL 6 HOUR)
  GROUP BY 1
)
SELECT c.subject_id, c.hadm_id, c.stay_id, c.age, c.female, c.admission_type, c.first_careunit,
  DATETIME_DIFF(c.ext_time, c.vent_start, MINUTE) / 60.0 AS vent_hours,
  DATETIME_DIFF(c.ext_time, c.intime, MINUTE) / 60.0 AS icu_hours_before_ext,
  EXTRACT(HOUR FROM c.ext_time) AS ext_hour,
  IF(c.reint_time IS NOT NULL AND c.reint_time <= DATETIME_ADD(c.ext_time, INTERVAL {fh} HOUR), 1, 0) AS reintubated,
  IF(c.death_time IS NOT NULL AND c.death_time <= DATETIME_ADD(c.ext_time, INTERVAL {fh} HOUR)
     AND (c.reint_time IS NULL OR c.reint_time > DATETIME_ADD(c.ext_time, INTERVAL {fh} HOUR)), 1, 0) AS died_no_reint,
  s.sofa, ch.charlson_comorbidity_index AS charlson,
  IFNULL(va.vaso, 0) AS vaso_24h, IFNULL(se.sed, 0) AS sedation_6h
FROM coh c
LEFT JOIN {{derived}}.first_day_sofa s ON s.stay_id = c.stay_id
LEFT JOIN {{derived}}.charlson ch ON ch.hadm_id = c.hadm_id
LEFT JOIN va ON va.stay_id = c.stay_id
LEFT JOIN se ON se.stay_id = c.stay_id
"""


def hourly_sql(cfg, spec, hours: int) -> str:
    table, key, extra, cols = spec
    aggs = ",\n  ".join(f"AVG(x.{c}) AS {k}" for k, c in cols.items())
    return _coh(cfg) + f"""
SELECT c.stay_id,
  CAST(FLOOR(DATETIME_DIFF(c.ext_time, x.charttime, MINUTE) / 60) AS INT64) AS h,
  {aggs}
FROM coh c JOIN {{derived}}.{table} x ON x.{key} = c.{key} {extra}
 AND x.charttime > DATETIME_SUB(c.ext_time, INTERVAL {hours} HOUR) AND x.charttime <= c.ext_time
GROUP BY 1, 2
"""
