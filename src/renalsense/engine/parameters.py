"""The six measurements, their worsening direction, and the two engine settings.

Copied exactly from Shrey's config (as used in notebook 10). Do not change these
values without telling Shrey: every engine column depends on them.
"""

# Which way is "bad" for each measurement.
# Example: eGFR going DOWN is bad; creatinine going UP is bad.
PARAMETERS = {
    "egfr": {"name": "eGFR", "worsening_direction": "decreasing"},
    "creatinine": {"name": "Serum Creatinine", "worsening_direction": "increasing"},
    "uacr": {"name": "UACR", "worsening_direction": "increasing"},
    "systolic_bp": {"name": "Systolic Blood Pressure", "worsening_direction": "increasing"},
    "diastolic_bp": {"name": "Diastolic Blood Pressure", "worsening_direction": "increasing"},
    "hba1c": {"name": "HbA1c", "worsening_direction": "increasing"},
}

# Engine settings for pattern detection, NOT clinical thresholds (Shrey's own note).
MIN_WORSENING_CONSISTENCY = 2 / 3   # at least 2 of 3 visit steps must move the "bad" way
MIN_WORSENING_PARAMETERS = 2        # at least 2 measurements must worsen together

# ---- Column names the engine produces (used to build and check the table) ----

# 10 long-term columns per measurement (whole history, V1 to V4)
LONG_TERM_METRICS = [
    "baseline", "latest", "absolute_change", "percentage_change",
    "slope_per_day", "slope_per_year", "variability_std",
    "average_rate_per_day", "acceleration", "trend",
]

# 5 recent-change columns per measurement (V3 to V4 only)
RECENT_METRICS = ["previous", "change", "change_percent", "direction", "rate"]

# 4 patient-level columns (all six measurements looked at together)
PATIENT_LEVEL_COLUMNS = [
    "worsening_signal_count",
    "multi_signal_deterioration",
    "concurrent_worsening_detected",
    "concurrent_worsening_transition_count",
]

# 6 x 10 + 4 = 64 long-term columns, in the same order as notebook 10
LONG_TERM_COLUMNS = [
    f"{p}_{m}" for p in PARAMETERS for m in LONG_TERM_METRICS
] + PATIENT_LEVEL_COLUMNS

# 6 x 5 = 30 recent-change columns, in the same order as notebook 10
RECENT_COLUMNS = [f"{p}_{m}" for p in PARAMETERS for m in RECENT_METRICS]

# 64 + 30 = 94 engine columns
ENGINE_COLUMNS = LONG_TERM_COLUMNS + RECENT_COLUMNS
