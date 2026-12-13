import pandas as pd


def validate_dataset(df: pd.DataFrame) -> dict:
    if df is None or df.empty:
        raise ValueError("Dataset is empty.")
    if len(df.columns) < 2:
        raise ValueError("Dataset must contain at least one feature and one target column.")
    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names detected.")
    if df.dropna(how="all").empty:
        raise ValueError("Dataset contains no usable rows.")
    if len(df) < 20:
        raise ValueError("At least 20 rows are required.")

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "numerical_columns": df.select_dtypes(include="number").columns.tolist(),
        "categorical_columns": df.select_dtypes(exclude="number").columns.tolist(),
    }
