from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class Config:
    # --- data: MIMIC-IV icu + mimic-code derived concepts on BigQuery (physionet-data), full cohort ---
    hosp_dataset: str = ""                # "" = auto-detect newest
    icu_dataset: str = ""
    derived_dataset: str = ""             # mimic-code concepts (ventilation, vitalsign, bg, ...)
    min_vent_hours: float = 24.0          # first invasive ventilation episode of the ICU stay, >= 24 h
    failure_hours: int = 48               # re-intubation within 48 h of extubation = failure
    death_handling: str = "exclude"       # death < 48 h without re-intubation: exclude | failure
    seq_hours: int = 24                   # hourly sequence before extubation
    lab_hours: int = 48                   # last lab value within 48 h
    min_age: int = 18
    split: tuple = (0.7, 0.15, 0.15)      # by patient
    seed: int = 42

    # --- GRU + static model (PyTorch, resumable) ---
    gru_hidden: int = 64
    static_hidden: int = 64
    dropout: float = 0.2
    batch_size: int = 256
    lr: float = 1e-3
    epochs: int = 60
    patience: int = 8

    # --- XGBoost baseline ---
    xgb_rounds: int = 2000
    xgb_depth: int = 4
    xgb_lr: float = 0.03

    n_boot: int = 500

    # --- outputs + checkpoints (private GCS bucket, auto-created) ---
    work_dir: str = "/kaggle/working/extubation"
    cache_dir: str = "/tmp/extubation_cache"
    project_id: str = ""
    bucket: str = ""
    bucket_location: str = "US"
    gcs_prefix: str = "mimic-extubation-failure"
    run_name: str = "main"
    local_store: str = ""
    ckpt_every_min: float = 5.0
    device: str = ""

    def datasets(self) -> dict:
        return {"hosp": (self.hosp_dataset, ["mimiciv_3_1_hosp", "mimiciv_hosp", "mimiciv_2_2_hosp"], "patients"),
                "icu": (self.icu_dataset, ["mimiciv_3_1_icu", "mimiciv_icu", "mimiciv_2_2_icu"], "icustays"),
                "derived": (self.derived_dataset, ["mimiciv_3_1_derived", "mimiciv_derived", "mimiciv_2_2_derived"],
                            "ventilation")}

    def to_dict(self):
        return asdict(self)
