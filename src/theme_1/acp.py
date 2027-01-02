import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from src.data.processing.processing_data_theme_1 import theme_1_data_standardized

movies_metadata = pd.read_csv("data/processed/tmdb_movies_all_data.csv")[["id", "title_movies"]]

# CORRELATION MATRIX
corr_matrix = theme_1_data_standardized.corr()

# EIGENVALUES & EIGENVECTORS
eigenvalues, eigenvectors = np.linalg.eigh(corr_matrix)

# DESC EIGENVALUES ORDER
sorted_indices = np.argsort(eigenvalues)[::-1]

eigenvalues = eigenvalues[sorted_indices]
eigenvectors = eigenvectors[:, sorted_indices]

print(eigenvalues)
print("=" * 30)
print(eigenvectors)

# VARIANCE ANALYSIS
variance = eigenvalues
cumulative_variance = np.cumsum(variance)

variance_percentage = variance / np.sum(variance) * 100
cumulative_percentage = np.cumsum(variance_percentage)

variance_table = pd.DataFrame(
    {
        "Variance": variance,
        "Cumulative variance": cumulative_variance,
        "Variance percentage": variance_percentage,
        "Cumulative variance percentage": cumulative_percentage
    },
    index = [f"C{i + 1}" for i in range(len(eigenvalues))]
)

print(variance_table.round(3))

# KAISER CRITERION
kaiser_components = eigenvalues[eigenvalues > 1]
print("***\nKAISER criterion:", len(kaiser_components))

# CUMULATIVE VARIANCE THRESHOLD
variance_threshold = 80

significant_components = np.where(cumulative_percentage >= variance_threshold)[0][0] + 1
print("***\nComponents for cumulative variance threshold:", significant_components)

# CATTELL CRITERION
components = range(1, len(eigenvalues) + 1)

plt.figure(figsize = (8, 5))
plt.plot(components, eigenvalues, marker = "o")
plt.title("Scree Plot")
plt.xlabel("Principal Components")
plt.ylabel("Eigenvalues")
plt.xticks(components)
plt.grid(True)
plt.savefig("src/theme_1/figures/scree_plot.png", dpi = 300, bbox_inches = "tight")

eps = eigenvalues[:-1] - eigenvalues[1:]
d = eps[:-1] - eps[1:]

if np.any(d < 0):
    k3 = np.where(d < 0)[0][0] + 2
else:
    k3 = None

criteria = {
    "Kaiser": len(kaiser_components),
    "Variance": significant_components,
    "Cattell": k3
}

nr_components = min(value for value in criteria.values() if value is not None)
print("Criteria:", criteria)
print("Number of significant components:", nr_components)

# FACTORIAL CORRELATIONS
selected_eigenvectors = eigenvectors[:, :nr_components]
selected_eigenvalues = eigenvalues[:nr_components]

factorial_correlations = (selected_eigenvectors * np.sqrt(selected_eigenvalues))
factorial_correlations_table = pd.DataFrame(
    data = factorial_correlations,
    index = theme_1_data_standardized.columns,
    columns = [f"C{i + 1}" for i in range(nr_components)]
)
print(factorial_correlations_table.round(3))

plt.figure(figsize = (10, 5))
sns.heatmap(
    data = factorial_correlations_table,
    vmin = -1,
    vmax = 1,
    cmap = "coolwarm",
    fmt = ".2f",
    annot = True
)
plt.title("Factorial correlations")
plt.savefig("src/theme_1/figures/factorial_corr.png", dpi = 300, bbox_inches = "tight")

# COMPONENTS SCORES
components_scores = (theme_1_data_standardized.to_numpy() @ selected_eigenvectors)

components_scores_table = pd.DataFrame(
    components_scores,
    columns = [f"C{i + 1}" for i in range(nr_components)]
)

components_scores_table.insert(0, "title", movies_metadata["title_movies"].to_numpy())
components_scores_table.insert(0, "id", movies_metadata["id"].to_numpy())

plt.figure(figsize = (10, 5))
plt.scatter(
    components_scores_table["C1"],
    components_scores_table["C2"],
    alpha = 0.5
)
plt.xlabel("C1")
plt.ylabel("C2")
plt.title("Factorial scores")
plt.grid(True)
plt.savefig("src/theme_1/figures/factorial_scores.png", dpi = 300, bbox_inches = "tight")

# STANDARDIZED SCORES
standardized_scores = (components_scores / np.sqrt(selected_eigenvalues))

standardized_scores_table = pd.DataFrame(
    standardized_scores,
    columns = [f"C{i + 1}" for i in range(nr_components)]
)

standardized_scores_table.insert(0, "title", movies_metadata["title_movies"].to_numpy())
standardized_scores_table.insert(0, "id", movies_metadata["id"].to_numpy())

