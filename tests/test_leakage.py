"""No target or excluded column may ever reach a model.

Part 1 (now): the 4 engine leakage checks from notebook 10.
Part 2 (build step 3): checks on the model feature lists will be added here.
"""
import pandas as pd

from renalsense.config import NEVER_AS_INPUT
from renalsense.engine import ENGINE_COLUMNS, run_leakage_checks


def _result(results, number):
    return next(r for r in results if r["check"] == number)


def test_all_four_leakage_checks_pass(workbook, engine_table, full_table):
    longitudinal, _, _ = workbook
    results = run_leakage_checks(longitudinal, engine_table, full_table)
    assert len(results) == 4
    for r in results:
        assert r["passed"], f"CHECK {r['check']} failed: {r['name']} ({r['detail']})"


def test_check1_latest_is_v4(workbook, engine_table, full_table):
    longitudinal, _, _ = workbook
    assert _result(run_leakage_checks(longitudinal, engine_table, full_table), 1)["passed"]


def test_check2_no_target_in_engine_columns():
    assert not set(NEVER_AS_INPUT) & set(ENGINE_COLUMNS)


def test_check3_only_v1_to_v4(workbook):
    longitudinal, _, _ = workbook
    assert set(longitudinal["visit"]) <= {"V1", "V2", "V3", "V4"}


def test_check4_own_patient_data(workbook, engine_table, full_table):
    longitudinal, _, _ = workbook
    assert _result(run_leakage_checks(longitudinal, engine_table, full_table), 4)["passed"]


# ---- The checks must also FAIL when something is wrong (otherwise they prove nothing) ----

def test_check2_catches_a_leaked_target(workbook, engine_table, full_table):
    longitudinal, _, targets = workbook
    leaky = engine_table.merge(targets[["patient_id", "Future_eGFR_12m"]], on="patient_id")
    assert not _result(run_leakage_checks(longitudinal, leaky, full_table), 2)["passed"]


def test_check3_catches_a_future_visit(workbook, engine_table, full_table):
    longitudinal, _, _ = workbook
    extra = longitudinal[longitudinal["visit"] == "V4"].head(1).copy()
    extra["visit"] = "V5"
    with_v5 = pd.concat([longitudinal, extra], ignore_index=True)
    assert not _result(run_leakage_checks(with_v5, engine_table, full_table), 3)["passed"]


def test_check4_catches_mixed_up_patients(workbook, engine_table, full_table):
    longitudinal, _, _ = workbook
    mixed = engine_table.copy()
    mixed["egfr_baseline"] = mixed["egfr_baseline"].iloc[::-1].values   # shuffle patients
    assert not _result(run_leakage_checks(longitudinal, mixed, full_table), 4)["passed"]


def test_validate_visits_catches_missing_visit(workbook):
    import pytest
    from renalsense.data import validate_visits
    longitudinal, _, _ = workbook
    broken = longitudinal.drop(longitudinal.index[0])   # remove P001 V1
    with pytest.raises(ValueError):
        validate_visits(broken)
