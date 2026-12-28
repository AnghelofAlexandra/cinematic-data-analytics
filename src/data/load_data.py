import pandas as pd

# PATHS TO ORIGINAL FILES
MOVIES_PATH = "data/raw/tmdb_5000_movies.csv"
CREDITS_PATH = "data/raw/tmdb_5000_credits.csv"

# LOAD DATASETS
movies = pd.read_csv(MOVIES_PATH)
credits = pd.read_csv(CREDITS_PATH)

# CHECKING DIMENSIONS
print("=" * 30)

print("***\nMovies:", str(movies.shape))
print("***\nCredits:", str(credits.shape))

# CHECKING COLMUNS
print("=" * 30)

print("***\nMovies columns:", str(movies.columns.tolist()))
print("***\nCredits columns:", str(credits.columns.tolist()))

# CHECKING DATA
print("=" * 30)

print("***\nMovies:\n", movies.head())
print("***\nCredits:\n", credits.head())

# CHECKING ID COLUMNS
print("=" * 30)

print("***\nMovies ID:", movies["id"].dtype)
print("***\nCredits movie id:", credits["movie_id"].dtype)

# CHECKING MISSING VALUES
print("=" * 30)

print("***\nMovies:", movies["id"].isna().sum())
print("***\nCredits:", credits["movie_id"].isna().sum())

# CHECKING DUPLICATES
print("=" * 30)

print("***\nMovies:", movies["id"].duplicated().sum())
print("***\nCredits:", credits["movie_id"].duplicated().sum())

# CHECKING MATCHING IDs
print("=" * 30)

print("IDs in movies AND credits", len(set(movies["id"]) & set(credits["movie_id"])))
print("all IDs match" if len(set(movies["id"]) & set(credits["movie_id"])) == movies.shape[0] else "some IDs don't match")

# MERGING DATASETS
movies_allData = pd.merge(
    left = movies,
    right = credits,
    how = "inner",
    left_on = "id",
    right_on = "movie_id",
    suffixes = ("_movies", "_credits"),
    validate = "one_to_one"
)

# CHECKING MERGE RESULT
print("=" * 30)

print("***Merged data:\n", movies_allData.head())
print("***Merged data size:", movies_allData.shape)

# REMOVING REDUNDANT COLUMNS
movies_allData = movies_allData.drop(columns = ["movie_id", "title_credits"])

# CHECKING RESULT
print("=" * 30)

print("***Merged data:\n", movies_allData.head())
print("***Merged data size:", movies_allData.shape)

# SAVING DATA
MOVIES_ALL_DATA_PATH = "data/processed/tmdb_movies_all_data.csv"
movies_allData.to_csv(MOVIES_ALL_DATA_PATH, index = False)
print("Dataset saved successfully!\n\n\n")

# INFO FROM DATA
print(movies_allData.info())

# DATA FOR THEME 1
theme_1_movie_data = movies_allData.drop(columns = ["homepage", "tagline"])

# DESCRIPTIVE STATISTICS FOR NUMERICAL VARIABLES
numeric_columns = ["budget", "revenue", "popularity", "runtime", "vote_average", "vote_count"]
print(movies_allData[numeric_columns].describe().T)

# CHECKING ZERO VALUES 
print("=" * 30)

zero_counts = (theme_1_movie_data[numeric_columns] == 0).sum()
print("Checking zero values:\n\n" + str(zero_counts))

# CHECKING Na
print("=" * 30)

missing_counts = theme_1_movie_data[numeric_columns].isna().sum()
print("Checking missing values:\n\n" + str(missing_counts))

# CHECKING MOVIES WITH NO VOTES
print("=" * 30)

no_votes = theme_1_movie_data[theme_1_movie_data["vote_count"] == 0]
print("Movies with no votes:\n" + str(no_votes))
print("Average rating for movies with no votes:\n" + str(no_votes["vote_average"].value_counts()))
print("Average rating for movies with at least one vote but zero rating:\n",
    theme_1_movie_data[
        (theme_1_movie_data["vote_count"] > 0) &
        (theme_1_movie_data["vote_average"] == 0)
    ][["title_movies", "vote_average", "vote_count"]].value_counts()
)