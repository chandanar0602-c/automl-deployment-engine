import pandas as pd


def detect_drift(reference: pd.DataFrame, current: pd.DataFrame, threshold: float = 0.20):
    numeric_columns = reference.select_dtypes(include="number").columns
    common = [column for column in numeric_columns if column in current.columns]
    report = {}
    drift_detected = False

    for column in common:
        old_mean = float(reference[column].mean())
        new_mean = float(current[column].mean())
        relative_change = abs(new_mean - old_mean) / max(abs(old_mean), 1e-6)
        drift = relative_change > threshold
        report[column] = {
            "reference_mean": old_mean,
            "current_mean": new_mean,
            "relative_change": float(relative_change),
            "drift": bool(drift),
        }
        drift_detected = drift_detected or drift

    return {"drift_detected": drift_detected, "features": report,
            "method": "relative change in numeric feature means"}
