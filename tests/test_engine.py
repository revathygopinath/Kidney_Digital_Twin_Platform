"""Engine must reproduce the notebook 10 feature table (75 patients) and Shrey's P001 values.

The reference file tests/reference/notebook10_feature_table.csv was made by running
notebook 10's own code cells, unchanged, on the same workbook.
"""
import numpy as np
import pandas as pd
import pytest

from conftest import REFERENCE_DIR
from renalsense.engine import (
    ENGINE_COLUMNS,
    LONG_TERM_COLUMNS,
    RECENT_COLUMNS,
    build_feature_row,
    calculate_longitudinal_features,
)

REFERENCE_CSV = REFERENCE_DIR / "notebook10_feature_table.csv"


# ---------- 1. Shrey's P001 test values ----------

def p001_by_hand():
    """P001's 4 real visits, typed in by hand (dates and values from the workbook)."""
    return pd.DataFrame({
        "patient_id": ["P001"] * 4,
        "visit": ["V1", "V2", "V3", "V4"],
        "date": pd.to_datetime(["2026-01-17", "2026-04-16", "2026-07-19", "2026-10-13"]),
        "egfr": [76.7, 77.8, 77.1, 76.1],
        "creatinine": [1.14, 1.11, 1.14, 1.09],
        "uacr": [27.5, 33.5, 31.2, 33.2],
        "systolic_bp": [132, 130, 131, 132],
        "diastolic_bp": [80, 81, 78, 79],
        "hba1c": [6.1, 6.1, 6.2, 6.0],
    })


def test_p001_egfr_values_typed_by_hand():
    egfr = calculate_longitudinal_features(p001_by_hand())["egfr"]
    assert egfr["slope_per_year"] == pytest.approx(-1.0078, abs=1e-4)
    assert egfr["variability_std"] == pytest.approx(0.7136, abs=1e-4)
    assert egfr["average_rate_per_day"] == pytest.approx(-0.002238, abs=1e-6)
    assert egfr["acceleration"] == pytest.approx(-0.000132, abs=1e-6)


def test_p001_egfr_values_from_workbook(engine_table):
    p001 = engine_table.set_index("patient_id").loc["P001"]
    assert p001["egfr_slope_per_year"] == pytest.approx(-1.0078, abs=1e-4)
    assert p001["egfr_variability_std"] == pytest.approx(0.7136, abs=1e-4)
    assert p001["egfr_average_rate_per_day"] == pytest.approx(-0.002238, abs=1e-6)
    assert p001["egfr_acceleration"] == pytest.approx(-0.000132, abs=1e-6)


def test_p001_matches_review_slides_6_and_7(engine_table):
    """The worked P001 example shown on slides 6 and 7 of the review deck."""
    p = engine_table.set_index("patient_id").loc["P001"]
    assert p["egfr_baseline"] == 76.7 and p["egfr_latest"] == 76.1
    assert p["egfr_absolute_change"] == pytest.approx(-0.6)
    assert p["egfr_percentage_change"] == pytest.approx(-0.78, abs=0.005)
    assert p["egfr_trend"] == "decreasing"
    assert p["egfr_previous"] == 77.1
    assert p["egfr_change"] == pytest.approx(-1.0)
    assert p["egfr_change_percent"] == pytest.approx(-1.30, abs=0.005)
    assert p["egfr_direction"] == "decreasing"
    assert p["egfr_rate"] == pytest.approx(-0.0116, abs=5e-5)
    assert p["worsening_signal_count"] == 4
    assert bool(p["multi_signal_deterioration"]) is True
    assert p["concurrent_worsening_transition_count"] == 3
    assert bool(p["concurrent_worsening_detected"]) is True


# ---------- 2. Size and column checks ----------

def test_column_counts():
    assert len(LONG_TERM_COLUMNS) == 64
    assert len(RECENT_COLUMNS) == 30
    assert len(ENGINE_COLUMNS) == 94
    assert len(set(ENGINE_COLUMNS)) == 94   # no duplicates


def test_engine_table_shape(engine_table):
    assert engine_table.shape == (75, 95)   # patient_id + 94 engine columns
    assert engine_table["patient_id"].is_unique


def test_full_table_shape(full_table):
    assert full_table.shape == (75, 110)


# ---------- 3. Full-table match against notebook 10 ----------

def _compare_tables(new: pd.DataFrame, ref: pd.DataFrame):
    assert list(new.columns) == list(ref.columns), "column names or order differ from notebook 10"
    assert new["patient_id"].tolist() == ref["patient_id"].tolist(), "patient order differs"
    problems = []
    for col in ref.columns:
        a, b = new[col], ref[col]
        if pd.api.types.is_bool_dtype(b):
            ok = (a.astype(bool).values == b.values).all()
        elif pd.api.types.is_numeric_dtype(b):
            ok = np.allclose(a.astype(float).values, b.astype(float).values,
                             rtol=0, atol=1e-9, equal_nan=True)
        else:
            ok = (a.astype(str).values == b.astype(str).values).all()
        if not ok:
            problems.append(col)
    assert not problems, f"columns that differ from notebook 10: {problems}"


def test_full_table_matches_notebook10(full_table):
    reference = pd.read_csv(REFERENCE_CSV)
    assert reference.shape == (75, 110)
    _compare_tables(full_table, reference)


# ---------- 4. One new patient gives the same row as the big table ----------

def test_single_patient_row_matches_table(workbook, engine_table):
    longitudinal, _, _ = workbook
    for pid in ["P001", "P002", "P075"]:
        row = build_feature_row(longitudinal[longitudinal["patient_id"] == pid])
        expected = engine_table.set_index("patient_id").loc[pid]
        for col in ENGINE_COLUMNS:
            if isinstance(expected[col], str):
                assert row[col] == expected[col], (pid, col)
            else:
                assert row[col] == pytest.approx(expected[col], abs=1e-12), (pid, col)


def test_build_feature_row_rejects_two_patients(workbook):
    longitudinal, _, _ = workbook
    two = longitudinal[longitudinal["patient_id"].isin(["P001", "P002"])]
    with pytest.raises(ValueError):
        build_feature_row(two)
