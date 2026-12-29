import pandas as pd

from preprocessing import q2_replace_nan

movies_all_data = pd.read_csv("data/processed/tmdb_movies_all_data.csv")
numeric_columns = ["budget", "revenue", "popularity", "runtime", "vote_average", "vote_count"]

# REPLACE ZERO VALUES
theme_1_data = movies_all_data[numeric_columns].copy()
theme_1_data = theme_1_data.replace(0, pd.NA)
theme_1_data = q2_replace_nan(theme_1_data)
# ---

# SAVE
theme_1_data.to_csv("data/processed/theme_1_movie_data.csv", index = False)