"""One place for paths and project rules. Change a rule here, not inside other files."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DATASET = ROOT / "data" / "raw" / "Digital_Twin_Kidney_Synthetic_Shared_Dataset.xlsx"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "data" / "outputs"
MODELS_DIR = ROOT / "models"

# --- agreed project definitions (confirmed by the project lead) ---
INDEX_VISIT = "V4"                      # prediction point for every patient
HORIZONS_MONTHS = (6, 12)               # measured from Visit 4
FLAG_DROP_THRESHOLD = 5.0               # flag = 1 if (V4 eGFR - 12m eGFR) >= 5; reconstructed, not clinical

# --- model rules ---
RANDOM_SEED = 42
N_FOLDS = 5
TOP_K_TREND_FEATURES = 5                # chosen inside each training fold
STABILITY_MIN_FOLDS = 3                 # feature must be chosen in at least 3 of 5 folds

# --- exploratory score categories (not clinical risk classes) ---
CATEGORY_CUTS = (0.33, 0.66)            # low < 0.33 <= medium <= 0.66 < high

# --- columns that must never be model inputs ---
NEVER_AS_INPUT = [
    "Future_eGFR_6m", "Future_eGFR_12m", "Synthetic_Deterioration_Flag",
    "Synthetic_Pattern", "Projected_State_12m", "Synthetic_Risk_Band", "Last_eGFR",
]

MODEL_VERSION = "v0.3-prototype-dev"
DISCLAIMER = ("Synthetic data. Technical feasibility prototype. "
              "Not clinically validated. For hypothetical scenario demonstration only.")
