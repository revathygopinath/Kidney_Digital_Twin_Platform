"""Run the engine for one patient or for all patients and return one flat feature row each.

What this file gives you:
  - build_feature_row(patient_visits)   one patient  -> 1 row  (patient_id + 94 engine columns)
  - build_feature_table(longitudinal)    all patients -> 75 rows x 95 columns
  - build_full_table(...)                engine table + Patient_Master + Prediction_Targets -> 75 x 110
  - run_leakage_checks(...)              the 4 leakage checks from notebook 10

The numbers are the same as notebook 10 (tests/test_engine.py checks this).
"""
import pandas as pd

from ..config import INDEX_VISIT, NEVER_AS_INPUT
from .changes import calculate_changes
from .longitudinal import calculate_longitudinal_features
from .parameters import ENGINE_COLUMNS, PARAMETERS, RECENT_COLUMNS

ALLOWED_VISITS = ("V1", "V2", "V3", "V4")   # visits up to and including the index visit


def build_feature_row(patient_visits: pd.DataFrame) -> dict:
    """Turn ONE patient's visits into one flat row: patient_id + 94 engine columns.

    patient_visits needs these columns:
      patient_id, date, egfr, creatinine, uacr, systolic_bp, diastolic_bp, hba1c

    Example: P001's 4 visit rows go in, and out comes a dict like
      {"patient_id": "P001", "egfr_baseline": 76.7, ..., "hba1c_rate": -0.002326}
    The app will use this for a NEW patient typed in by hand.
    """
    patient_visits = patient_visits.copy()
    patient_visits["date"] = pd.to_datetime(patient_visits["date"])

    patient_ids = patient_visits["patient_id"].unique()
    if len(patient_ids) != 1:
        raise ValueError(f"build_feature_row expects ONE patient, got {len(patient_ids)}: {list(patient_ids)}")
    patient_id = patient_ids[0]

    # Long-term part (64 columns): whole history V1..V4
    features = calculate_longitudinal_features(patient_visits)
    row = {"patient_id": patient_id}
    for parameter in PARAMETERS:
        for metric, value in features[parameter].items():
            row[f"{parameter}_{metric}"] = value
    for key, value in features["_patient_level"].items():
        row[key] = value

    # Recent part (30 columns): the change into the LAST visit (V4, the index visit)
    last_visit = calculate_changes(patient_visits).iloc[-1]
    for column in RECENT_COLUMNS:
        row[column] = last_visit[column]

    return row


def build_feature_table(longitudinal: pd.DataFrame) -> pd.DataFrame:
    """Run the engine for every patient: 75 rows x 95 columns (patient_id + 94 engine columns).

    Patients stay in the same order as in the workbook (P001, P002, ...),
    exactly like notebook 10.
    """
    rows = [
        build_feature_row(patient_df)
        for _, patient_df in longitudinal.groupby("patient_id", sort=False)
    ]
    table = pd.DataFrame(rows)
    return table[["patient_id"] + ENGINE_COLUMNS]


def build_full_table(engine_table: pd.DataFrame,
                     patient_master: pd.DataFrame,
                     targets: pd.DataFrame) -> pd.DataFrame:
    """Add the patient facts and the targets: 95 + 7 + 8 = 110 columns.

    Same merge as notebook 10. Synthetic_Pattern is in BOTH sheets, so pandas
    names them Synthetic_Pattern_x (from Patient_Master) and Synthetic_Pattern_y
    (from Prediction_Targets). We keep these names so later steps match the notebooks.

    Remember: the target columns are ANSWERS. They are here for training and
    checking only, never as model inputs (see config.NEVER_AS_INPUT).
    """
    full = engine_table.merge(patient_master, on="patient_id", how="left")
    full = full.merge(targets, on="patient_id", how="left")
    return full


def run_leakage_checks(longitudinal: pd.DataFrame,
                       engine_table: pd.DataFrame,
                       full_table: pd.DataFrame) -> list:
    """The 4 leakage checks from notebook 10. Returns a list of results (one dict per check).

    "Leakage" means the model secretly gets information it should not have,
    like a student seeing the answer key. These checks make sure that cannot
    happen inside the engine.
    """
    results = []

    # CHECK 1: "latest" eGFR must equal the real V4 eGFR (anchored at the index date)
    v4 = longitudinal[longitudinal["visit"] == INDEX_VISIT][["patient_id", "egfr"]]
    v4 = v4.rename(columns={"egfr": "v4_egfr"})
    check1 = full_table[["patient_id", "egfr_latest"]].merge(v4, on="patient_id")
    mismatches = int((check1["egfr_latest"] != check1["v4_egfr"]).sum())
    passed = mismatches == 0 and len(check1) == len(full_table)
    results.append({
        "check": 1,
        "name": "latest value equals each patient's V4 value",
        "passed": passed,
        "detail": f"{mismatches} mismatches out of {len(check1)}",
    })

    # CHECK 2: no target or excluded column among the ENGINE columns
    # (notebook 10 checked the 3 targets; we check the full never-as-input list, which includes them)
    leaked = sorted(set(NEVER_AS_INPUT) & set(engine_table.columns))
    results.append({
        "check": 2,
        "name": "no target or excluded column inside the engine features",
        "passed": len(leaked) == 0,
        "detail": f"found: {leaked}",
    })

    # CHECK 3: no visit after V4 was used
    visits_used = sorted(longitudinal["visit"].unique().tolist())
    results.append({
        "check": 3,
        "name": "no visit beyond V4 used",
        "passed": set(visits_used) <= set(ALLOWED_VISITS),
        "detail": f"visits present: {visits_used}",
    })

    # CHECK 4: each patient's features come from their own data only.
    # Notebook 10 spot-checked 3 random patients; here we check ALL patients
    # (baseline eGFR must equal their own V1 eGFR).
    v1 = longitudinal[longitudinal["visit"] == "V1"][["patient_id", "egfr"]]
    v1 = v1.rename(columns={"egfr": "v1_egfr"})
    check4 = engine_table[["patient_id", "egfr_baseline"]].merge(v1, on="patient_id")
    wrong = check4.loc[check4["egfr_baseline"] != check4["v1_egfr"], "patient_id"].tolist()
    results.append({
        "check": 4,
        "name": "each patient's features come from their own data only",
        "passed": len(wrong) == 0 and len(check4) == len(engine_table),
        "detail": f"{len(check4) - len(wrong)} of {len(engine_table)} patients OK; wrong: {wrong}",
    })

    return results
