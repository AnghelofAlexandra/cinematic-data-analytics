# Cinematic Data Analytics

A Python-based data analysis project exploring patterns and relationships in movie data using statistical methods and machine learning techniques.

## Project Overview

Cinematic Data Analytics explores the TMDB 5000 Movie Dataset to identify patterns in movie characteristics and discover relationships between variables such as budget, revenue, popularity, runtime and audience ratings.

The project is developed as part of the _Software Development for Data Analysis_ university course and combines statistical analysis with practical Python implementation.

The analysis is organized around three main topics:

- **Principal Component Analysis (PCA) and Factor Analysis (FA)** – dimensionality reduction and identification of underlying patterns in movie data.
- **Discriminant Analysis** – classification of observations using discriminant functions.
- **Cluster Analysis** – grouping movies based on similarities in their characteristics.

## Project Structure

```text
cinematic-data-analytics/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── src/
│   ├── data/
│   │   ├── preprocessing/
│   │   │   ├── preprocessing.py
│   │   │   └── preprocess_data_theme_1.py
│   │   │
│   │   ├── processing/
│   │   │   └── processing_data_theme_1.py
│   │   │
│   │   └── load_data.py
│   │
│   └── theme_1/
│       ├── figures/
│       │   ├── scree_plot.png
│       │   ├── factorial_corr.png
│       │   └── factorial_scores.png
│       │
│       └── acp.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Current Progress

### Data Preparation – Completed

- Loading and merging the original movie and credits datasets.
- Initial data exploration and descriptive statistics.
- Identification and treatment of missing and zero values.
- Median imputation for missing numerical values.
- Selection of six numerical variables:
  - Budget
  - Revenue
  - Popularity
  - Runtime
  - Vote average
  - Vote count
- Standardization of the selected variables.

### Theme 1 – PCA and Factor Analysis

**Principal Component Analysis (PCA) – In Progress**

The PCA implementation currently includes:

- Calculation of the correlation matrix.
- Eigenvalue and eigenvector computation.
- Selection of principal components.
- Explained variance analysis.
- Calculation and visualization of factorial correlations.
- Calculation of factorial scores.
- Calculation of standardized factorial scores.

#### Preliminary Results

The first two principal components explain approximately **72.70% of the total variance**:

- PC1: 53.20%
- PC2: 19.50%

Two principal components were retained based on the component selection criteria.

#### Scree Plot

The scree plot illustrates the eigenvalues associated with each principal component and supports the component selection process.

![Scree Plot](src/theme_1/figures/scree_plot.png)

#### Factorial Correlations

The factorial correlation analysis indicates that:

- PC1 is strongly associated with vote count, revenue, popularity and budget.
- PC2 is primarily associated with vote average and runtime.

These results suggest two distinct dimensions of variation related to commercial performance and audience ratings/movie duration.

![Factorial Correlations](src/theme_1/figures/factorial_corr.png)

#### Factorial Scores

Factorial scores represent the position of each movie in the space defined by the retained principal components.

Movies with similar coordinates have relatively similar profiles with respect to the analyzed variables, as represented in the retained component space.

![Factorial Scores](src/theme_1/figures/factorial_scores.png)

_Note: These findings are preliminary. The PCA analysis is still being developed._

**Factor Analysis (FA) – Planned**

### Upcoming Stages

- Completion of the PCA analysis.
- Factor Analysis.
- Discriminant Analysis.
- Cluster Analysis.

## Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn

## Dataset

This project uses the TMDB 5000 Movie Dataset, available on Kaggle.

**Source:** [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)

The dataset contains information about approximately 4,800 movies, including budgets, revenues, ratings, popularity, genres, cast and crew.

The original CSV files are not included in this repository. To reproduce the project, download the dataset from Kaggle and place the files in the `data/raw/` directory.

**Acknowledgement:** The dataset was generated using the TMDb API. This project is not endorsed or certified by TMDb.

## Installation and Setup

1. Clone the repository:

```bash
git clone https://github.com/AnghelofAlexandra/cinematic-data-analytics.git
cd cinematic-data-analytics
```

2. Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

4. Download the dataset from Kaggle and place the CSV files in `data/raw/`.

5. Run the PCA analysis from the project root directory:

```bash
python -m src.theme_1.acp
```

## Project Status

This project is under development. The implementation and documentation will be updated as each analysis stage is completed.
