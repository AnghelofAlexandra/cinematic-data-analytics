import pandas as pd

def mean_replace_nan(data: pd.DataFrame):
    for col in data.columns:
        if data[col].isna().any():
            data[col] = data[col].fillna(data[col].mean())

    return data.astype(float)
# ---

def q2_replace_nan(data: pd.DataFrame):
    for col in data.columns:
        if data[col].isna().any():
            data[col] = data[col].fillna(data[col].median())

    return data.astype(float)
# ---            