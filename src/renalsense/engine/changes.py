"""Recent (visit-to-visit) changes: previous, change, change percent, direction, rate.

Same logic as Shrey's calculate_changes() in notebook 10. The math is unchanged.
"""
import pandas as pd

from .parameters import PARAMETERS


def determine_direction(change):
    """Turn a number into a word: baseline / increasing / decreasing / stable.

    Example: -1.0 -> "decreasing". The first visit has no previous visit, so its
    change is empty (NaN) and it gets the word "baseline".
    """
    if pd.isna(change):
        return "baseline"
    if change > 0:
        return "increasing"
    if change < 0:
        return "decreasing"
    return "stable"


def calculate_changes(df: pd.DataFrame) -> pd.DataFrame:
    """Add 5 recent-change columns per measurement to EVERY visit row.

    Example for P001 eGFR at V4 (V3 was 77.1, V4 is 76.1, 86 days apart):
      egfr_previous = 77.1, egfr_change = -1.0, egfr_change_percent = -1.297,
      egfr_direction = "decreasing", egfr_rate = -1.0 / 86 = -0.011628 per day.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["patient_id", "date"]).reset_index(drop=True)

    df["days_since_previous_visit"] = df.groupby("patient_id")["date"].diff().dt.days

    for parameter in PARAMETERS:
        previous_column = f"{parameter}_previous"
        change_column = f"{parameter}_change"
        percentage_column = f"{parameter}_change_percent"
        direction_column = f"{parameter}_direction"
        rate_column = f"{parameter}_rate"

        df[previous_column] = df.groupby("patient_id")[parameter].shift(1)
        df[change_column] = df[parameter] - df[previous_column]
        df[percentage_column] = (df[change_column] / df[previous_column].abs()) * 100
        df[direction_column] = df[change_column].apply(determine_direction)
        df[rate_column] = df[change_column] / df["days_since_previous_visit"]

    return df
