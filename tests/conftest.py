"""Shared test setup.

This lets the tests find our code in src/ without installing anything,
and loads the workbook ONCE so every test can reuse it.
"""
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

REFERENCE_DIR = Path(__file__).resolve().parent / "reference"


@pytest.fixture(scope="session")
def workbook():
    from renalsense.data import load_all
    longitudinal, patient_master, targets = load_all()
    return longitudinal, patient_master, targets


@pytest.fixture(scope="session")
def engine_table(workbook):
    from renalsense.engine import build_feature_table
    longitudinal, _, _ = workbook
    return build_feature_table(longitudinal)


@pytest.fixture(scope="session")
def full_table(workbook, engine_table):
    from renalsense.engine import build_full_table
    _, patient_master, targets = workbook
    return build_full_table(engine_table, patient_master, targets)
