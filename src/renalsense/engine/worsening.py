"""Patient-level signals: worsening signals and co-worsening.

Same logic as Shrey's detect_worsening_signals() and detect_co_worsening()
in notebook 10. The math is unchanged.
"""
import pandas as pd

from .parameters import MIN_WORSENING_CONSISTENCY, MIN_WORSENING_PARAMETERS, PARAMETERS


def detect_worsening_signals(patient_df: pd.DataFrame):
    """List the measurements that CONSISTENTLY move the bad way.

    Example (P001): eGFR went down in 2 of its 3 visit steps -> 2/3 = 0.67,
    which reaches the 2/3 setting, so eGFR counts as a worsening signal.
    """
    worsening = []
    total_transitions = len(patient_df) - 1
    if total_transitions <= 0:
        return worsening

    for parameter, metadata in PARAMETERS.items():
        changes = patient_df[parameter].diff().dropna()
        if len(changes) == 0:
            continue
        expected_direction = metadata["worsening_direction"]

        if expected_direction == "decreasing":
            worsening_steps = int((changes < 0).sum())
        elif expected_direction == "increasing":
            worsening_steps = int((changes > 0).sum())
        else:
            continue

        consistency = worsening_steps / len(changes)
        overall_change = patient_df[parameter].iloc[-1] - patient_df[parameter].iloc[0]

        if consistency >= MIN_WORSENING_CONSISTENCY:
            worsening.append({
                "parameter": parameter,
                "consistency": round(consistency, 3),
                "overall_change": round(float(overall_change), 4),
            })

    return worsening


def detect_co_worsening(patient_df: pd.DataFrame):
    """Count visit steps where 2 or more measurements got worse AT THE SAME TIME.

    Example (P001): V1->V2 had 2 worsening, V2->V3 had 4, V3->V4 had 4,
    so all 3 steps count: transition count = 3, detected = True.
    """
    patient_df = patient_df.sort_values("date").reset_index(drop=True)
    transition_results = []

    for index in range(1, len(patient_df)):
        previous, current = patient_df.iloc[index - 1], patient_df.iloc[index]
        worsening_parameters = []

        for parameter, metadata in PARAMETERS.items():
            previous_value, current_value = previous[parameter], current[parameter]
            if pd.isna(previous_value) or pd.isna(current_value):
                continue
            change = current_value - previous_value
            expected_direction = metadata["worsening_direction"]
            is_worsening = (
                (expected_direction == "decreasing" and change < 0)
                or (expected_direction == "increasing" and change > 0)
            )
            if is_worsening:
                worsening_parameters.append(parameter)

        transition_results.append({"worsening_parameter_count": len(worsening_parameters)})

    co_worsening_transitions = [
        t for t in transition_results if t["worsening_parameter_count"] >= MIN_WORSENING_PARAMETERS
    ]

    return {
        "co_worsening_detected": len(co_worsening_transitions) > 0,
        "co_worsening_transition_count": len(co_worsening_transitions),
    }
