"""Build the engine feature table and save it.

Run from the project folder:
    python scripts/build_features.py

It creates data/processed/shrey_engine_features.csv (75 rows x 110 columns),
the same file notebook 10 used to make, and prints the 4 leakage checks.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from renalsense.config import PROCESSED_DIR  # noqa: E402
from renalsense.data import load_all  # noqa: E402
from renalsense.engine import build_feature_table, build_full_table, run_leakage_checks  # noqa: E402


def main():
    longitudinal, patient_master, targets = load_all()
    engine_table = build_feature_table(longitudinal)
    full_table = build_full_table(engine_table, patient_master, targets)

    print(f"Engine table: {engine_table.shape[0]} patients x {engine_table.shape[1] - 1} engine columns")
    print(f"Full table:   {full_table.shape[0]} rows x {full_table.shape[1]} columns")

    print("\nLeakage checks:")
    all_ok = True
    for r in run_leakage_checks(longitudinal, engine_table, full_table):
        print(f"  CHECK {r['check']}: {'PASS' if r['passed'] else 'FAIL'} - {r['name']} ({r['detail']})")
        all_ok = all_ok and r["passed"]

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_DIR / "shrey_engine_features.csv"
    full_table.to_csv(out, index=False)
    print(f"\nSaved: {out}")
    if not all_ok:
        sys.exit("A leakage check FAILED - do not use this table for modelling.")


if __name__ == "__main__":
    main()
