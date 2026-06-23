# Macro Hedonic Pricing vs Hyper-Local Comparable Sales

## A Comparative Analysis of Linear Regression and K-Nearest Neighbors Regression for California Housing Valuation

Research-grade end-to-end machine learning project comparing two competing real-estate valuation philosophies using the California Housing dataset.

---

## Research Question

How do **Macro Hedonic Pricing** (Linear Regression) and **Hyper-Local Comparable Sales** (KNN Regression) differ in predictive performance, interpretability, geographic sensitivity, computational efficiency, scalability, and robustness when predicting California housing prices?

---

## Project Structure

```
project/
├── data/
│   └── housing.csv
├── notebooks/
│   └── california_housing_research.ipynb
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── modeling.py
│   ├── evaluation.py
│   ├── visualization.py
│   ├── statistical_testing.py
│   ├── robustness_analysis.py
│   └── utils.py
├── models/
├── reports/
│   ├── figures/
│   ├── tables/
│   ├── results/
│   └── research_report.md
├── requirements.txt
├── README.md
└── main.py
```

---

## Setup Instructions

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
# Clone or navigate to the project directory
cd FAIML

# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

### Run the Full Pipeline

```bash
python main.py
```

This executes all 20 research phases and generates:
- 16+ visualizations in `reports/figures/`
- Comparison tables in `reports/tables/`
- JSON results in `reports/results/`
- Full research report in `reports/research_report.md`
- Trained models in `models/`

### Run the Jupyter Notebook

```bash
jupyter notebook notebooks/california_housing_research.ipynb
```

---

## Dataset Description

**Source**: California Housing dataset (1990 U.S. Census)

| Feature | Description |
|---------|-------------|
| longitude | Block group longitude |
| latitude | Block group latitude |
| housing_median_age | Median house age in block group |
| total_rooms | Total rooms in block group |
| total_bedrooms | Total bedrooms in block group |
| population | Block group population |
| households | Number of households |
| median_income | Median income (tens of thousands) |
| median_house_value | **Target** — Median house value ($) |
| ocean_proximity | Distance to ocean category |

- **Records**: 20,640 census block groups
- **Missing values**: 207 in `total_bedrooms` (1.0%)
- **Target cap**: Values capped at $500,001 (luxury market censoring)

---

## Methodology

### Valuation Philosophies

| Philosophy | Model | Approach |
|------------|-------|----------|
| Macro Hedonic Pricing | Linear / Ridge / Lasso Regression | Global weighted combination of property characteristics |
| Hyper-Local Comparable Sales | KNN Regression | Local neighborhood-based comparable sales valuation |

### Pipeline Phases

1. Data quality assessment
2. Domain understanding
3. Exploratory data analysis (univariate, bivariate, geographic, multivariate)
4. Data cleaning (median imputation, deduplication, outlier analysis)
5. Feature engineering (rooms_per_household, bedrooms_per_room, population_per_household)
6. Preprocessing (StandardScaler/MinMaxScaler, OneHotEncoder, ColumnTransformer)
7. Data splitting (70% train / 15% validation / 15% test)
8. Baseline benchmark (DummyRegressor)
9. Model training and evaluation
10. Repeated 10-fold CV (3 repeats)
11. Hyperparameter tuning (GridSearchCV)
12. Paired t-test (statistical significance)
13. Computational performance profiling
14. Visualization suite (16 figures)
15. Interpretability analysis
16. Robustness analysis
17. Comparative research matrix
18–20. Discussion, threats to validity, conclusions

---

## Results Summary

Run `python main.py` to generate current results. Key findings from the latest run:

| Metric | Linear Regression | KNN Regression |
|--------|-------------------|----------------|
| Test RMSE | ~$67,741 | ~$56,605 |
| Test R² | ~0.67 | ~0.77 |
| CV Stability | Higher variance | Lower variance |
| Training Time | Faster | Slower |
| Interpretability | High (coefficients) | Low (local black-box) |

**Statistical Test**: Paired t-test rejects H₀ (p < 0.001) — KNN significantly outperforms Linear Regression.

**Verdict**: Hyper-Local Comparable Sales (KNN) better captures spatial heterogeneity in California housing markets, while Macro Hedonic Pricing (Linear Regression) offers superior interpretability and computational efficiency.

See `reports/research_report.md` for the full academic report.

---

## Reproducibility Guide

| Parameter | Value |
|-----------|-------|
| random_state | 42 |
| Train / Val / Test | 70% / 15% / 15% |
| CV folds | 10 |
| CV repeats | 3 |
| Missing imputation | Median (total_bedrooms) |
| Categorical encoding | OneHotEncoder |
| Best scaler | StandardScaler (determined empirically) |

All random seeds are fixed in `src/utils.py`. Re-running `python main.py` produces identical splits and comparable results.

### Saved Artifacts

```
models/
├── best_linear_model.joblib
├── best_knn_model.joblib
└── preprocessor.joblib

reports/figures/     # 16 visualization files
reports/tables/      # CSV comparison tables
reports/results/     # JSON metrics and quality reports
```

---

## Academic Use

This project is designed for:
- Fundamentals of AI & ML academic submissions
- Final semester projects
- Research-style comparative studies
- Technical demonstrations and viva examinations
- Professional portfolio showcase

---

## License

Academic and educational use.
