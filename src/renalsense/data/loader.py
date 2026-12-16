"""Load the sheets of the shared workbook and standardise column names.

Example:
    from renalsense.data import load_longitudinal
    visits = load_longitudinal()      # 300 rows: 75 patients x 4 visits
"""
import pandas as pd

from ..config import RAW_DATASET

# Workbook names -> the lowercase names Shrey's engine expects (same as notebook 10)
LONGITUDINAL_RENAME = {
    "Patient_ID": "patient_id", "Date": "date", "Visit": "visit",
    "eGFR": "egfr", "Creatinine": "creatinine", "UACR": "uacr",
    "SBP": "systolic_bp", "DBP": "diastolic_bp", "HbA1c": "hba1c",
}

EXPECTED_VISITS = ["V1", "V2", "V3", "V4"]


def load_longitudinal(path=RAW_DATASET) -> pd.DataFrame:
    """300 rows, one per patient visit, with lowercase column names and real dates."""
    df = pd.read_excel(path, sheet_name="Longitudinal_Data")
    df = df.rename(columns=LONGITUDINAL_RENAME)
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_patient_master(path=RAW_DATASET) -> pd.DataFrame:
    """75 rows of patient facts (age, sex, diabetes, hypertension, BMI, ...)."""
    df = pd.read_excel(path, sheet_name="Patient_Master")
    return df.rename(columns={"Patient_ID": "patient_id"})


def load_targets(path=RAW_DATASET) -> pd.DataFrame:
    """75 rows of ANSWERS (future eGFR, flag, ...). Never use these as model inputs."""
    df = pd.read_excel(path, sheet_name="Prediction_Targets")
    return df.rename(columns={"Patient_ID": "patient_id"})


def validate_visits(longitudinal: pd.DataFrame) -> None:
    """Stop with a clear message if the visits are not exactly V1, V2, V3, V4 in date order.

    Example of a problem it catches: a patient with only 3 visits, or a V5 row.
    """
    problems = []
    for patient_id, visits in longitudinal.groupby("patient_id", sort=False):
        labels = visits["visit"].tolist()
        if sorted(labels) != EXPECTED_VISITS:
            problems.append(f"{patient_id}: visits are {labels}, expected {EXPECTED_VISITS}")
            continue
        in_date_order = visits.sort_values("date")["visit"].tolist()
        if in_date_order != EXPECTED_VISITS:
            problems.append(f"{patient_id}: visit dates are not in V1-V4 order ({in_date_order})")
        if visits["date"].isna().any():
            problems.append(f"{patient_id}: missing visit date")
    if problems:
        raise ValueError("Visit problems found:\n  " + "\n  ".join(problems))


def load_all(path=RAW_DATASET):
    """Load and check everything at once: (longitudinal, patient_master, targets)."""
    longitudinal = load_longitudinal(path)
    validate_visits(longitudinal)
    return longitudinal, load_patient_master(path), load_targets(path)
