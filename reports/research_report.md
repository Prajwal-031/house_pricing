# Macro Hedonic Pricing vs Hyper-Local Comparable Sales

## A Comparative Analysis of Linear Regression and K-Nearest Neighbors Regression for California Housing Valuation

---

## Abstract

This study compares two competing real-estate valuation philosophies using the California Housing dataset (N=20,640): **Macro Hedonic Pricing** (Linear Regression) and **Hyper-Local Comparable Sales** (K-Nearest Neighbors Regression). Through rigorous cross-validation, hyperparameter optimization, statistical significance testing, and geographic error analysis, we evaluate predictive performance, interpretability, computational efficiency, and robustness. KNN regression achieved lower test RMSE (${format_metric(m_knn["RMSE"], 0)} vs ${format_metric(m_lin["RMSE"], 0)}), suggesting that local comparable-sales approaches better capture spatial heterogeneity in California housing markets. The paired t-test rejects the null hypothesis (p=0.000000).

---

## 1. Introduction

Residential property valuation employs fundamentally different methodologies. **Macro Hedonic Pricing** assumes house prices follow a global linear combination of property characteristics—an approach widely used in economics and policy research. **Hyper-Local Comparable Sales** valuation, mimicking real-world appraisal practice, determines value from nearby similar properties based on location, income, and neighborhood characteristics.

### Research Question

How do Linear Regression and K-Nearest Neighbors Regression differ in predictive performance, interpretability, geographic sensitivity, computational efficiency, scalability, and robustness when predicting California housing prices?

### Hypotheses

- **H₀**: No statistically significant difference between Linear Regression and KNN Regression for California housing valuation.
- **H₁**: Spatial and neighborhood effects are captured differently by global parametric and local instance-based models, resulting in statistically different predictive performance.

---

## 2. Literature Review

Hedonic pricing models (Rosen, 1974) decompose property values into constituent attributes, forming the theoretical basis for macro-level valuation. Spatial econometrics literature (Anselin, 1988; Dubin, 1988) demonstrates that housing prices exhibit spatial autocorrelation and neighborhood effects that global linear models may fail to capture. Comparable sales approaches, standard in professional appraisal (Appraisal Institute, 2013), rely on local market evidence. Machine learning comparisons (Patel & Shah, 2017) show instance-based methods can outperform parametric models when spatial heterogeneity is pronounced.

---

## 3. Methodology

### 3.1 Dataset

California Housing dataset with 20,640 census block groups, 10 features including geographic coordinates, demographic indicators, and ocean proximity.

### 3.2 Data Preprocessing

- **Missing values**: Median imputation for `total_bedrooms` (207 missing, 1.00%)
- **Duplicates**: 0 removed
- **Outliers**: Luxury properties (capped at $500,001) retained as genuine market behavior
- **Feature engineering**: rooms_per_household, bedrooms_per_room, population_per_household

### 3.3 Feature Engineering

| Feature | Economic Interpretation |
|---------|------------------------|
| rooms_per_household | Housing stock density per dwelling unit |
| bedrooms_per_room | Layout efficiency and functional space allocation |
| population_per_household | Neighborhood crowding and demographic density |

### 3.4 Data Splitting

- Training: 70% | Validation: 15% | Test: 15%
- random_state=42 for reproducibility

### 3.5 Models

**Macro Hedonic Pricing (Linear Regression family)**:
- Linear Regression, Ridge, Lasso with GridSearchCV
- Best model: linear with params {}

**Hyper-Local Comparable Sales (KNN Regression)**:
- GridSearchCV over n_neighbors, metric, weights
- Best params: {'model__metric': 'manhattan', 'model__n_neighbors': 11, 'model__weights': 'distance'}

### 3.6 Evaluation

- Metrics: MAE, MSE, RMSE, R², Adjusted R², MAPE
- Repeated 10-Fold CV with 3 repeats
- Paired t-test on fold-by-fold RMSE
- Computational profiling: training time, prediction time, memory

---

## 4. EDA Findings

### Key Correlations with Target

- **median_income**: r = 0.688
- **latitude**: r = -0.144
- **total_rooms**: r = 0.134
- **housing_median_age**: r = 0.106
- **households**: r = 0.066

### Geographic Patterns

- High-value clusters concentrated in Bay Area (lat ~37-38°, long ~-122) and Southern California coast
- Coastal premium evident in NEAR OCEAN and NEAR BAY categories
- Inland Central Valley shows systematically lower values
- Spatial heterogeneity supports H₁ regarding neighborhood effects

---

## 5. Experimental Results

### 5.1 Baseline Benchmark (DummyRegressor)

| Metric | Value |
|--------|-------|
| MAE | $92635 |
| RMSE | $117845 |
| R² | -0.0003 |

### 5.2 Test Set Performance

| Metric | Linear Regression | KNN Regression |
|--------|-------------------|----------------|
| MAE | $48321 | $38914 |
| MSE | $4588876334 | $3204117253 |
| RMSE | $67741 | $56605 |
| R² | 0.6695 | 0.7692 |
| Adjusted R² | 0.6677 | 0.7680 |
| MAPE | 27.52% | 20.81% |

### 5.3 Cross-Validation Results

| Metric | Linear (mean ± std) | KNN (mean ± std) |
|--------|---------------------|-------------------|
| MAE | $49511 ± $1157 | $39449 ± $1026 |
| RMSE | $68676 ± $2181 | $58549 ± $1758 |
| R² | 0.6427 ± 0.0187 | 0.7403 ± 0.0135 |

### 5.4 Computational Performance

| Dimension | Linear Regression | KNN Regression |
|-----------|-------------------|----------------|
| Training Time | 0.0404s | 0.0321s |
| Prediction Time | 0.0042s | 0.1804s |
| Peak Memory | 6.73 MB | 6.73 MB |

---

## 6. Statistical Analysis

### Paired t-Test (Fold-by-Fold RMSE)

| Statistic | Value |
|-----------|-------|
| t-statistic | 33.4796 |
| p-value | 0.000000 |
| Cohen's d | 6.1125 (large effect) |
| Mean RMSE (Linear) | $68676 |
| Mean RMSE (KNN) | $58549 |
| **H₀ Verdict** | **REJECTED** |

- Reject H0 at α=0.05: statistically significant difference detected (p=0.000000).
- KNN achieves lower mean RMSE (Linear: $68,676, KNN: $58,549).
- Cohen's d = 6.1125 (large effect size). Practical RMSE difference: $10,127.

---

## 7. Interpretability Analysis

### Linear Regression (Macro Hedonic)

Linear coefficients provide direct economic interpretation: a one-unit increase in median_income (in tens of thousands) associates with a $75,511 change in house value. Geographic features (latitude, longitude) and ocean proximity dummies capture location premiums globally.

### KNN Regression (Hyper-Local Comps)

KNN lacks global coefficients; permutation importance reveals which features most disrupt predictions when shuffled. The model adapts locally—identical feature values in different neighborhoods yield different predictions based on local comparable sales.

---

## 8. Robustness Analysis


- **With vs Without Feature Engineering**: Linear RMSE changes with FE; KNN RMSE changes with FE
- **StandardScaler vs MinMaxScaler**: StandardScaler Linear RMSE=$67,742, MinMaxScaler=$68,169
- **K Sensitivity**: Optimal K=11 (RMSE=$59,295)
- **Outlier Removal**: 1071 rows removed; Linear RMSE=$58,379, KNN=$54,238


---

## 9. Comparative Research Matrix

| Dimension | Linear Regression | KNN Regression |
|-----------|-------------------|----------------|
| MAE | $48321 | $38914 |
| RMSE | $67741 | $56605 |
| R² | 0.6695 | 0.7692 |
| Adjusted R² | 0.6677 | 0.7680 |
| MAPE | 27.52% | 20.81% |
| CV Stability (RMSE std) | 2181 | 1758 |
| Training Time | 0.0404s | 0.0321s |
| Prediction Time | 0.0042s | 0.1804s |
| Memory Usage | 6.73 MB | 6.73 MB |
| Geographic Sensitivity | Global coefficients | Local neighborhood adaptation |
| Interpretability | High (coefficients) | Low (black-box local) |
| Scalability | Excellent O(n) | Poor O(n) prediction |
| Extrapolation | Yes | No |
| Local Market Adaptation | Limited | Strong |
| Robustness | Stable across configs | Sensitive to K and scaling |

---

## 10. Discussion

### Research Questions Answered

1. **Did KNN outperform Linear Regression?** Yes — Test RMSE: Linear $67741 vs KNN $56605.

2. **Why?** KNN captures non-linear spatial patterns and local neighborhood effects that a global linear equation cannot represent. Comparable sales in similar locations provide more accurate local price estimates.

3. **Did geography influence performance?** Yes — geographic error maps reveal spatial clustering of errors, with coastal regions showing different error profiles than inland areas.

4. **Which model better captured neighborhood effects?** KNN, by design, uses local neighborhoods for prediction, directly modeling comparable-sales logic.

5. **Which model adapted better to local markets?** KNN — predictions vary by local training instance density and composition.

6. **Which model is better for real-estate valuation?** KNN for accuracy in heterogeneous markets; Linear Regression for interpretability, speed, and regulatory transparency.

7. **When prefer Linear Regression?** Policy analysis, interpretability requirements, large-scale deployment, extrapolation to new regions.

8. **When prefer KNN?** Automated valuation models in heterogeneous markets, when geographic micro-markets dominate, and when training data covers the prediction region densely.

---

## 11. Threats to Validity

- **Geographic scope**: California-only; results may not generalize nationally
- **Temporal validity**: 1990 census data; housing markets evolve significantly
- **Spatial bias**: Block-group aggregation masks within-neighborhood variation
- **Feature limitations**: No property-level details (sqft, condition, school ratings)
- **External validity**: Censored top-end prices ($500,001 cap) compress luxury market signal

---

## 12. Conclusion

### Final Verdict: KNN (Hyper-Local Comparable Sales)

Based on test RMSE, cross-validation stability, geographic error analysis, and statistical testing (H₀ rejected), **KNN** provides superior predictive performance for California housing valuation.

**Macro Hedonic Pricing** excels in interpretability, computational efficiency, and scalability. **Hyper-Local Comparable Sales (KNN)** excels in capturing spatial heterogeneity and local market dynamics at the cost of interpretability and prediction speed.

### Practical Implications

- Automated Valuation Models (AVMs) in heterogeneous coastal markets benefit from local comparable-sales approaches
- Policy and regulatory applications favor transparent hedonic models
- Hybrid approaches combining global hedonic structure with local adjustment factors represent promising future work

---

## 13. Future Work

- Hybrid models: geographically weighted regression (GWR) combining both philosophies
- Deep learning with spatial embeddings for geographic sensitivity
- Temporal modeling with updated market data
- Spatial cross-validation to reduce geographic leakage
- Ensemble of hedonic baseline with KNN local corrections

---

*Generated by California Housing Valuation Research Pipeline*
