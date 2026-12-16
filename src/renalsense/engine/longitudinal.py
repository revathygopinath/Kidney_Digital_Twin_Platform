"""Long-term features per measurement: baseline, latest, changes, slope, variability, rates, acceleration, trend.

Same logic as Shrey's calculate_longitudinal_features() in notebook 10.
The math and the rounding are unchanged.
"""
import pandas as pd

from .parameters import MIN_WORSENING_PARAMETERS, PARAMETERS
from .worsening import detect_co_worsening, detect_worsening_signals


def calculate_longitudinal_features(patient_df: pd.DataFrame):
    """Work out the 10 long-term numbers for each measurement, plus 4 patient-level ones.

    Input: ONE patient's visits (columns: date + the six measurements).
    Output: a nested dict, e.g. features["egfr"]["slope_per_year"].

    Example (P001 eGFR 76.7 -> 77.8 -> 77.1 -> 76.1):
      slope_per_year = -1.0078, variability_std = 0.7136,
      average_rate_per_day = -0.002238, acceleration = -0.000132.
    """
    patient_df = patient_df.sort_values("date").reset_index(drop=True)
    features = {}

    for parameter in PARAMETERS:
        values = pd.to_numeric(patient_df[parameter], errors="coerce")
        valid = pd.DataFrame({"date": patient_df["date"], "value": values}).dropna()

        if len(valid) == 0:
            features[parameter] = {k: None for k in [
                "baseline", "latest", "absolute_change", "percentage_change",
                "slope_per_day", "slope_per_year", "variability_std",
                "average_rate_per_day", "acceleration"]}
            features[parameter]["trend"] = "insufficient_data"
            continue

        baseline = float(valid["value"].iloc[0])
        latest = float(valid["value"].iloc[-1])
        absolute_change = latest - baseline
        percentage_change = (absolute_change / abs(baseline)) * 100 if baseline != 0 else None

        days = (valid["date"] - valid["date"].iloc[0]).dt.days.astype(float)
        values_list = valid["value"].astype(float)

        # Slope: least-squares regression of value against days elapsed
        # (a "line of best fit" through all visits, not just first and last)
        if len(valid) >= 2 and days.iloc[-1] != 0:
            x_mean, y_mean = days.mean(), values_list.mean()
            numerator = ((days - x_mean) * (values_list - y_mean)).sum()
            denominator = ((days - x_mean) ** 2).sum()
            slope_per_day = numerator / denominator if denominator != 0 else None
        else:
            slope_per_day = None
        slope_per_year = slope_per_day * 365.25 if slope_per_day is not None else None

        # Variability: standard deviation of all values (how much they bounce around)
        variability_std = values_list.std(ddof=1) if len(values_list) >= 2 else 0.0

        # Visit-to-visit rates, used for BOTH average_rate_per_day AND acceleration
        visit_rates = []
        for index in range(1, len(valid)):
            pv, cv = float(valid["value"].iloc[index - 1]), float(valid["value"].iloc[index])
            days_between = (valid["date"].iloc[index] - valid["date"].iloc[index - 1]).days
            if days_between > 0:
                rate = (cv - pv) / days_between
                visit_rates.append({"rate": rate, "midpoint_day": (days.iloc[index - 1] + days.iloc[index]) / 2})

        average_rate_per_day = (
            sum(r["rate"] for r in visit_rates) / len(visit_rates) if visit_rates else None
        )

        # Acceleration: slope of the RATE over time - needs at least 3 transitions (4 visits)
        acceleration = None
        if len(visit_rates) >= 3:
            rate_x = pd.Series([r["midpoint_day"] for r in visit_rates], dtype=float)
            rate_y = pd.Series([r["rate"] for r in visit_rates], dtype=float)
            rx_mean, ry_mean = rate_x.mean(), rate_y.mean()
            num = ((rate_x - rx_mean) * (rate_y - ry_mean)).sum()
            den = ((rate_x - rx_mean) ** 2).sum()
            if den != 0:
                acceleration = num / den

        # Overall trend across all visits (not just first vs last)
        changes = values_list.diff().dropna()
        if len(changes) == 0:
            trend = "insufficient_data"
        else:
            inc, dec, stb = int((changes > 0).sum()), int((changes < 0).sum()), int((changes == 0).sum())
            if inc > dec and inc > stb:
                trend = "increasing"
            elif dec > inc and dec > stb:
                trend = "decreasing"
            elif stb > max(inc, dec):
                trend = "stable"
            else:
                trend = "fluctuating"

        features[parameter] = {
            "baseline": round(baseline, 4),
            "latest": round(latest, 4),
            "absolute_change": round(absolute_change, 4),
            "percentage_change": round(percentage_change, 4) if percentage_change is not None else None,
            "slope_per_day": round(float(slope_per_day), 8) if slope_per_day is not None else None,
            "slope_per_year": round(float(slope_per_year), 4) if slope_per_year is not None else None,
            "variability_std": round(float(variability_std), 4),
            "average_rate_per_day": round(float(average_rate_per_day), 8) if average_rate_per_day is not None else None,
            "acceleration": round(float(acceleration), 10) if acceleration is not None else None,
            "trend": trend,
        }

    worsening_signals = detect_worsening_signals(patient_df)
    co_worsening = detect_co_worsening(patient_df)

    features["_patient_level"] = {
        "worsening_signal_count": len(worsening_signals),
        "multi_signal_deterioration": len(worsening_signals) >= MIN_WORSENING_PARAMETERS,
        "concurrent_worsening_detected": co_worsening["co_worsening_detected"],
        "concurrent_worsening_transition_count": co_worsening["co_worsening_transition_count"],
    }

    return features
