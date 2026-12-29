import pandas as pd
import numpy as np

from src.data.processing.processing_data_theme_1 import theme_1_data_standardized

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