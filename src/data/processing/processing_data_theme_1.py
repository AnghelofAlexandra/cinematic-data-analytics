import pandas as pd

theme_1_data = pd.read_csv("data/processed/theme_1_movie_data.csv")

theme_1_data_standardized = theme_1_data.copy()
for col in theme_1_data_standardized.columns:
    mean = theme_1_data_standardized[col].mean()
    std = theme_1_data_standardized[col].std(ddof = 0)

    theme_1_data_standardized[col] = (theme_1_data[col] - mean) / std