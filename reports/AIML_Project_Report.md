---
title: "Macro Hedonic Pricing vs Hyper-Local Comparable Sales"
subtitle: "A Comparative Analysis of Linear Regression and K-Nearest Neighbors Regression for California Housing Valuation"
documentclass: academic-report
pages: 30
---

<div align="center">

# MACRO HEDONIC PRICING VS HYPER-LOCAL COMPARABLE SALES

## A Comparative Analysis of Linear Regression and K-Nearest Neighbors Regression for California Housing Valuation

---

**Submitted in partial fulfillment of the requirements for the award of**

**Bachelor of Technology (B.Tech)**

**in Artificial Intelligence and Machine Learning**

---

**Submitted By:**

[Student Name]

[Roll Number]

[Department of Artificial Intelligence and Machine Learning]

[College/University Name]

[City, State — PIN Code]

---

**Under the Guidance of:**

[Guide Name, Designation]

[Department of Artificial Intelligence and Machine Learning]

---

**Academic Year: 2025–2026**

</div>

---

\newpage

## CERTIFICATE

This is to certify that the project report entitled **"Macro Hedonic Pricing vs Hyper-Local Comparable Sales: A Comparative Analysis of Linear Regression and K-Nearest Neighbors Regression for California Housing Valuation"** submitted by **[Student Name]** (Roll No: **[Roll Number]**) in partial fulfillment of the requirements for the award of **Bachelor of Technology in Artificial Intelligence and Machine Learning** is a record of bonafide work carried out under my supervision and guidance.

The matter embodied in this report has not been submitted elsewhere for the award of any degree or diploma.

<br><br>

| | |
|---|---|
| **Place:** [City] | **Guide** |
| **Date:** [Submission Date] | [Guide Name] |
| | [Designation] |
| | [Department] |

<br>

| | |
|---|---|
| **Head of Department** | **External Examiner** |
| [HOD Name] | [Examiner Name] |
| [Designation] | [Designation] |

---

\newpage

## DECLARATION

I, **[Student Name]**, Roll Number **[Roll Number]**, a final-year student of **B.Tech Artificial Intelligence and Machine Learning** at **[College/University Name]**, hereby declare that the project report entitled **"Macro Hedonic Pricing vs Hyper-Local Comparable Sales: A Comparative Analysis of Linear Regression and K-Nearest Neighbors Regression for California Housing Valuation"** submitted to the Department of Artificial Intelligence and Machine Learning is my original work.

The work presented in this report has been carried out by me under the supervision of **[Guide Name]**. This report has not been submitted to any other university or institution for the award of any degree or diploma.

<br><br>

| | |
|---|---|
| **Place:** [City] | **Signature of the Student** |
| **Date:** [Submission Date] | **[Student Name]** |

---

\newpage

## ACKNOWLEDGEMENT

I would like to express my sincere gratitude to all individuals and institutions who contributed to the successful completion of this research project.

First and foremost, I extend my deepest appreciation to my project guide, **[Guide Name]**, for their continuous guidance, constructive criticism, and academic mentorship throughout the duration of this study. Their expertise in machine learning and research methodology significantly shaped the direction and quality of this work.

I am grateful to **[Head of Department Name]**, Head of the Department of Artificial Intelligence and Machine Learning, for providing the necessary infrastructure, laboratory facilities, and academic environment required to conduct this research.

I acknowledge the faculty members of the AIML department for imparting foundational knowledge in statistics, data science, and machine learning that enabled me to undertake this comparative study with methodological rigor.

I thank my classmates and peers for engaging in valuable discussions on model selection, evaluation metrics, and real-estate analytics that enriched my understanding of the problem domain.

Finally, I owe immeasurable gratitude to my family for their unwavering encouragement, patience, and support during the entire project development phase.

<br>

| | |
|---|---|
| **Place:** [City] | **[Student Name]** |
| **Date:** [Submission Date] | |

---

\newpage

## ABSTRACT

Accurate residential property valuation is a cornerstone of real-estate economics, mortgage lending, taxation, and urban planning. Two fundamentally different valuation philosophies dominate professional practice and academic research: **Macro Hedonic Pricing**, which models housing value through a global parametric equation over property attributes, and **Hyper-Local Comparable Sales Valuation**, which estimates price from nearby similar transactions. This project conducts a rigorous comparative analysis of these philosophies using **Linear Regression** and **K-Nearest Neighbors (KNN) Regression** on the California Housing dataset comprising 20,640 census block-group observations.

The study implements a complete end-to-end machine learning pipeline encompassing data quality assessment, exploratory data analysis, median imputation, feature engineering, preprocessing with StandardScaler and OneHotEncoder, stratified data splitting (70% training, 15% validation, 15% testing), baseline benchmarking, hyperparameter optimization via GridSearchCV, repeated 10-fold cross-validation with three repeats, paired t-test for statistical significance, computational profiling, interpretability analysis, and robustness evaluation. Engineered features—rooms per household, bedrooms per room, and population per household—were introduced to capture housing density and demographic composition effects.

Experimental results demonstrate that **KNN Regression** substantially outperforms **Linear Regression** on the held-out test set, achieving R² = **76.9%**, MAPE = **20.8%**, and RMSE = **$56,605**, compared to Linear Regression's R² = **67.0%**, MAPE = **27.5%**, and RMSE = **$67,741**. A paired t-test on fold-by-fold RMSE values rejects the null hypothesis of no performance difference (t = 33.48, p < 0.001, Cohen's d = 6.11), confirming both statistical and practical significance. Geographic error analysis reveals that KNN better captures spatial heterogeneity and neighborhood effects inherent in California's coastal premium and inland discount patterns.

While Linear Regression offers superior interpretability, extrapolation capability, and prediction speed (0.004 s vs 0.180 s), KNN provides stronger local market adaptation aligned with professional comparable-sales appraisal. The study concludes that **Hyper-Local Comparable Sales Valuation (KNN)** is more effective for California housing price prediction when predictive accuracy is the primary objective, though hybrid approaches combining global hedonic structure with local corrections represent promising future research.

**Keywords:** Hedonic Pricing, Comparable Sales, Linear Regression, KNN Regression, California Housing, Spatial Economics, Property Valuation, Machine Learning

---

\newpage

## TABLE OF CONTENTS

| S.No. | Chapter | Page |
|-------|---------|------|
| | Certificate | ii |
| | Declaration | iii |
| | Acknowledgement | iv |
| | Abstract | v |
| 1 | Introduction | 1 |
| 2 | Literature Review | 4 |
| 3 | Problem Statement | 7 |
| 4 | Objectives | 8 |
| 5 | Dataset Description | 9 |
| 6 | Methodology | 12 |
| 7 | System Architecture | 15 |
| 8 | Data Preprocessing | 17 |
| 9 | Exploratory Data Analysis | 20 |
| 10 | Model Development | 23 |
| 11 | Model Evaluation Metrics | 26 |
| 12 | Experimental Results | 28 |
| 13 | Comparative Analysis | 31 |
| 14 | Research Discussion | 33 |
| 15 | Threats to Validity | 37 |
| 16 | Conclusion | 39 |
| 17 | Future Scope | 41 |
| | References | 43 |
| | Appendices | 45 |

---

\newpage

## LIST OF FIGURES

| Figure No. | Title | Page |
|------------|-------|------|
| Fig. 6.1 | System Architecture of the ML Pipeline | 15 |
| Fig. 9.1 | Univariate Analysis — Histograms, KDE, and Boxplots | 20 |
| Fig. 9.2 | Bivariate Scatterplots — Features vs Target | 21 |
| Fig. 9.3 | Correlation Heatmap of Numerical Features | 21 |
| Fig. 9.4 | Geographic Housing Value Map (Latitude vs Longitude) | 22 |
| Fig. 9.5 | Multivariate Pairplot | 22 |
| Fig. 12.1 | Actual vs Predicted Price — Linear and KNN | 29 |
| Fig. 12.2 | Residual Plots — Linear and KNN | 29 |
| Fig. 12.3 | Prediction Error Distribution | 30 |
| Fig. 12.4 | Cross-Validation Performance Comparison | 30 |
| Fig. 12.5 | Model Performance Comparison Bar Chart | 31 |
| Fig. 12.6 | Geographic Prediction Error Map | 31 |
| Fig. 12.7 | Coastal vs Inland Error Comparison | 32 |
| Fig. 12.8 | Linear Regression Coefficient Ranking | 32 |
| Fig. 12.9 | KNN Permutation Feature Importance | 33 |
| Fig. 12.10 | KNN Hyperparameter Optimization Curve (K vs RMSE) | 33 |
| Fig. 12.11 | StandardScaler vs MinMaxScaler Comparison | 34 |

*Note: All figures are stored in `reports/figures/` and referenced throughout the report.*

---

\newpage

## LIST OF TABLES

| Table No. | Title | Page |
|-----------|-------|------|
| Table 5.1 | Dataset Feature Description | 9 |
| Table 5.2 | Data Quality Summary | 10 |
| Table 5.3 | Ocean Proximity Category Distribution | 11 |
| Table 8.1 | Preprocessing Pipeline Configuration | 18 |
| Table 8.2 | Data Split Statistics | 19 |
| Table 10.1 | Linear Model Hyperparameter Search Space | 24 |
| Table 10.2 | KNN Model Hyperparameter Search Space | 25 |
| Table 10.3 | Best Hyperparameters Selected | 25 |
| Table 11.1 | Evaluation Metrics — Definitions and Formulas | 26 |
| Table 12.1 | Baseline Benchmark Results (DummyRegressor) | 28 |
| Table 12.2 | Test Set Performance — Linear vs KNN | 28 |
| Table 12.3 | Cross-Validation Results (10-Fold × 3 Repeats) | 29 |
| Table 12.4 | Statistical Significance Test Results | 30 |
| Table 12.5 | Computational Performance Comparison | 31 |
| Table 13.1 | Comparative Research Matrix | 31 |
| Table 14.1 | Top Linear Regression Coefficients | 34 |

---

\newpage

# CHAPTER 1
# INTRODUCTION

## 1.1 Background

Residential property valuation constitutes one of the most economically significant prediction problems in modern society. Accurate estimates of housing prices influence mortgage underwriting, property taxation, insurance premium calculation, investment portfolio management, and urban infrastructure planning. In the United States alone, the residential real-estate market represents trillions of dollars in asset value, making even modest improvements in valuation accuracy materially consequential.

Traditionally, property valuation has been performed by licensed appraisers who combine market knowledge, property inspection, and analysis of recent comparable sales in the subject neighborhood. With the proliferation of large-scale housing datasets and advances in machine learning, automated valuation models (AVMs) have emerged as scalable alternatives capable of processing thousands of property records simultaneously.

However, not all automated approaches embody the same valuation philosophy. At a fundamental level, two competing paradigms exist:

1. **Macro Hedonic Pricing Models** treat housing value as a weighted combination of property characteristics applied uniformly across the entire market. The canonical representation is a global linear equation of the form:

   **Price = β₀ + β₁(Income) + β₂(Rooms) + β₃(Location) + ε**

2. **Hyper-Local Comparable Sales Models** treat housing value as determined by the prices of geographically and structurally similar nearby properties. This philosophy mirrors professional appraisal practice and is naturally represented by instance-based learning algorithms such as K-Nearest Neighbors Regression.

Understanding when and why each philosophy succeeds or fails has direct implications for both academic research in spatial econometrics and practical deployment of automated valuation systems.

## 1.2 Motivation

California presents a particularly compelling testbed for comparing these valuation philosophies. The state's housing market exhibits extreme spatial heterogeneity: coastal metropolitan areas such as San Francisco and Los Angeles command substantial location premiums, while inland regions in the Central Valley offer significantly lower price points. Neighborhood effects, ocean proximity, and income stratification create complex, potentially non-linear relationships that may favor local learning approaches over global parametric models.

The California Housing dataset, derived from the 1990 U.S. Census, provides geographically indexed observations at the census block-group level with features spanning demographics, housing stock characteristics, and location attributes. Its widespread use in machine learning education and research makes it an ideal foundation for a methodologically rigorous comparative study framed not merely as an algorithm comparison, but as a test of competing real-estate valuation theories.

## 1.3 Research Question

**How do Linear Regression (Macro Hedonic Pricing) and K-Nearest Neighbors Regression (Hyper-Local Comparable Sales) differ in terms of predictive performance, interpretability, geographic sensitivity, computational efficiency, scalability, and robustness when predicting California housing prices?**

## 1.4 Hypotheses

**Null Hypothesis (H₀):** There is no statistically significant difference between Linear Regression and K-Nearest Neighbors Regression for California housing valuation.

**Alternative Hypothesis (H₁):** California housing prices exhibit spatial and neighborhood effects that are captured differently by global parametric models and local instance-based models, resulting in statistically different predictive performance.

## 1.5 Scope of the Study

This project encompasses the complete machine learning lifecycle—from raw data ingestion through preprocessing, modeling, evaluation, statistical testing, and research reporting. The analysis is confined to the California Housing dataset and two representative models aligned with distinct valuation philosophies. Deep learning, ensemble methods, and temporal modeling are identified as future extensions but lie outside the current scope.

## 1.6 Organization of the Report

Chapter 2 reviews relevant literature in hedonic pricing, spatial econometrics, and machine learning for property valuation. Chapter 3 formalizes the problem statement and Chapter 4 states project objectives. Chapter 5 describes the dataset. Chapters 6–8 cover methodology, system architecture, and preprocessing. Chapter 9 presents EDA findings. Chapters 10–11 detail model development and evaluation metrics. Chapters 12–13 report experimental results and comparative analysis. Chapter 14 provides research discussion, Chapter 15 addresses threats to validity, Chapter 16 concludes, and Chapter 17 outlines future scope.

---

\newpage

# CHAPTER 2
# LITERATURE REVIEW

## 2.1 Hedonic Pricing Theory

The theoretical foundation of macro hedonic pricing was established by Rosen (1974), who demonstrated that the price of a differentiated product can be decomposed into implicit prices of its constituent attributes. In housing markets, attributes include structural characteristics (rooms, age), neighborhood quality (income, population density), and locational amenities (ocean proximity, accessibility). Rosen's framework justifies the use of multiple regression to estimate marginal implicit prices—the hedonic price of each attribute holding others constant.

Malpezzi (2003) extended hedonic modeling to international housing markets, demonstrating that income, household composition, and regulatory environment systematically influence housing prices across countries. These findings reinforce the economic validity of linear hedonic models for policy analysis and market characterization.

## 2.2 Spatial Econometrics and Neighborhood Effects

A significant limitation of standard hedonic models is their assumption of spatial independence. Anselin (1988) formalized spatial econometrics, showing that observations in geographic proximity exhibit spatial autocorrelation—nearby properties tend to have similar prices beyond what shared attributes explain. Dubin (1988) applied spatial autoregressive models to housing data, demonstrating that failing to account for spatial structure leads to biased coefficient estimates and suboptimal predictions.

Tobler's First Law of Geography states that "everything is related to everything else, but near things are more related than distant things." This principle directly supports the hyper-local comparable sales philosophy: property values in a neighborhood are jointly determined by local market conditions that global models may fail to capture.

## 2.3 Comparable Sales Valuation in Professional Practice

The Appraisal Institute (2013) defines the Sales Comparison Approach as the most common method for residential property valuation, wherein the appraiser identifies recent sales of properties similar to the subject in location, size, condition, and features. Adjustments are made for differences, and a value estimate is derived from the adjusted comparables. KNN Regression algorithmically operationalizes this approach by identifying the K most similar training instances and aggregating their target values.

## 2.4 Machine Learning for Housing Price Prediction

Patel and Shah (2017) compared multiple regression techniques on housing datasets, finding that non-parametric and ensemble methods often outperform simple linear models when feature interactions and non-linearities are present. However, they noted that linear models retain advantages in interpretability and computational efficiency.

Pace and Barry (1997) specifically addressed spatial dependence in housing data using geostatistical methods, achieving improvements over standard OLS regression by incorporating locational structure. More recently, deep learning approaches with spatial embeddings have shown promise, though they sacrifice the transparency valued in regulatory and policy contexts.

## 2.5 Research Gap

While numerous studies compare machine learning algorithms on housing data, relatively few frame the comparison explicitly as a test of competing valuation philosophies with accompanying statistical significance testing, geographic error analysis, and robustness evaluation across preprocessing configurations. This project addresses that gap through a research-grade comparative framework.

---

\newpage

# CHAPTER 3
# PROBLEM STATEMENT

Residential property valuation in geographically heterogeneous markets such as California requires balancing two competing requirements: **global consistency** (similar properties should receive similar valuations regardless of modeling approach) and **local accuracy** (properties in distinct neighborhoods should reflect local market conditions).

Linear Regression assumes that a single set of coefficients applies uniformly across all census block groups in California. This macro hedonic approach may inadequately represent localized market dynamics where, for example, an additional bedroom commands a different price premium in San Francisco's Mission District versus Fresno's suburban blocks.

K-Nearest Neighbors Regression makes no global parametric assumption. Instead, for each prediction, it identifies the most similar properties in the training data based on feature-space distance and returns a weighted average of their observed prices. This hyper-local approach directly encodes comparable-sales logic but provides limited interpretability and scales poorly at prediction time.

**The problem addressed by this project is to determine, through rigorous empirical comparison, which valuation philosophy—Macro Hedonic Pricing or Hyper-Local Comparable Sales—more effectively models California housing prices, and to characterize the trade-offs between predictive accuracy, interpretability, geographic sensitivity, and computational efficiency.**

---

\newpage

# CHAPTER 4
# OBJECTIVES

## 4.1 Primary Objective

To compare Macro Hedonic Pricing (Linear Regression) and Hyper-Local Comparable Sales (KNN Regression) for California housing valuation using a research-grade experimental framework.

## 4.2 Secondary Objectives

1. To perform comprehensive exploratory data analysis identifying geographic patterns, feature-target relationships, and data quality issues.
2. To implement a reproducible preprocessing pipeline with appropriate handling of missing values, categorical encoding, feature scaling, and data leakage prevention.
3. To engineer domain-informed features capturing housing density and demographic composition.
4. To establish a baseline benchmark using DummyRegressor before model training.
5. To optimize hyperparameters for both model families using GridSearchCV.
6. To evaluate models using MAE, MSE, RMSE, R², Adjusted R², and MAPE on held-out test data.
7. To assess model stability through repeated 10-fold cross-validation.
8. To test statistical significance of performance differences using a paired t-test.
9. To profile computational performance (training time, prediction time, memory usage).
10. To analyze model interpretability through coefficient examination and permutation importance.
11. To conduct robustness analysis across feature engineering, scaling methods, K values, and outlier sensitivity.
12. To generate geographic error maps and coastal vs inland error comparisons.
13. To synthesize findings into actionable recommendations for real-estate valuation practice.

---

\newpage

# CHAPTER 5
# DATASET DESCRIPTION

## 5.1 Dataset Overview

The **California Housing Dataset** used in this project contains aggregated housing and demographic information from the 1990 U.S. Census for California. Each record represents a **census block group**, the smallest geographic unit for which the Census Bureau publishes sample data. The dataset comprises **20,640 observations** and **10 features** (9 predictors and 1 target).

**Table 5.1: Dataset Feature Description**

| Feature | Type | Description |
|---------|------|-------------|
| longitude | Numerical | Block group longitude (°) |
| latitude | Numerical | Block group latitude (°) |
| housing_median_age | Numerical | Median house age in block group (years) |
| total_rooms | Numerical | Total rooms in block group |
| total_bedrooms | Numerical | Total bedrooms in block group |
| population | Numerical | Block group population |
| households | Numerical | Number of households in block group |
| median_income | Numerical | Median income (in tens of thousands of dollars) |
| ocean_proximity | Categorical | Distance category to the ocean |
| **median_house_value** | **Numerical (Target)** | **Median house value in block group ($)** |

## 5.2 Data Quality Summary

**Table 5.2: Data Quality Summary**

| Quality Dimension | Finding |
|-------------------|---------|
| Total Records | 20,640 |
| Total Features | 10 |
| Missing Values | 207 in `total_bedrooms` (1.00%) |
| Duplicate Records | 0 |
| Target Range | $14,999 – $500,001 |
| Target Mean | $206,856 |
| Target Std. Dev. | $115,396 |
| Geographic Coverage | Longitude [−124.35, −114.31], Latitude [32.54, 41.95] |

The target variable exhibits right-skew with values capped at $500,001, indicating censored observations for luxury properties. These capped values represent genuine high-end market behavior and were retained rather than treated as outliers.

## 5.3 Categorical Feature Distribution

**Table 5.3: Ocean Proximity Category Distribution**

| Category | Count | Percentage |
|----------|-------|------------|
| <1H OCEAN | 9,136 | 44.3% |
| INLAND | 6,551 | 31.7% |
| NEAR OCEAN | 2,658 | 12.9% |
| NEAR BAY | 2,290 | 11.1% |
| ISLAND | 5 | 0.02% |

Ocean proximity serves as a proxy for coastal amenity value, a critical determinant of California housing prices given the state's extensive coastline.

## 5.4 Engineered Features

Three domain-informed features were created during preprocessing:

| Engineered Feature | Formula | Economic Interpretation |
|--------------------|---------|------------------------|
| rooms_per_household | total_rooms / households | Housing stock density per dwelling unit |
| bedrooms_per_room | total_bedrooms / total_rooms | Layout efficiency; bedroom share of total space |
| population_per_household | population / households | Neighborhood crowding; household size proxy |

These features normalize block-group aggregates to per-household metrics, reducing confounding from varying block-group sizes and capturing compositional effects relevant to housing demand.

## 5.5 Why California Housing is a Regression Problem

The target variable `median_house_value` is a **continuous numerical quantity** measured in dollars. The objective is to predict this continuous value from input features—a canonical **supervised regression** problem. Unlike classification, which assigns discrete category labels, regression requires minimizing the deviation between predicted and actual continuous values, making metrics such as RMSE and MAE natural choices for evaluation.

---

\newpage

# CHAPTER 6
# METHODOLOGY

## 6.1 Research Design

This study adopts a **quantitative comparative experimental design**. Two models representing distinct valuation philosophies are trained on identical data splits with identical preprocessing pipelines (modulo hyperparameter tuning specific to each model family). Performance is evaluated on multiple dimensions: predictive accuracy, cross-validation stability, statistical significance, computational efficiency, interpretability, and robustness.

## 6.2 Experimental Protocol

The following protocol ensures reproducibility and methodological rigor:

1. **Data Quality Assessment** — Comprehensive profiling of shape, types, missing values, duplicates, and outliers.
2. **Exploratory Data Analysis** — Univariate, bivariate, geographic, and multivariate analysis with visualization.
3. **Data Cleaning** — Median imputation, duplicate removal, outlier analysis (retaining luxury properties).
4. **Feature Engineering** — Creation of three per-household density features.
5. **Preprocessing Pipeline** — ColumnTransformer with numerical scaling and categorical encoding.
6. **Data Splitting** — 70% train / 15% validation / 15% test with random_state = 42.
7. **Baseline Benchmark** — DummyRegressor (strategy = "mean").
8. **Hyperparameter Optimization** — GridSearchCV with 5-fold inner CV.
9. **Model Evaluation** — Full metric suite on held-out test set.
10. **Cross-Validation** — Repeated K-Fold (10 folds × 3 repeats = 30 evaluations).
11. **Statistical Testing** — Paired t-test on fold-by-fold RMSE.
12. **Computational Profiling** — Training time, prediction time, peak memory.
13. **Interpretability Analysis** — Coefficients (Linear) and permutation importance (KNN).
14. **Robustness Analysis** — Sensitivity to feature engineering, scaling, K, and outliers.

## 6.3 Data Splitting Strategy

| Split | Proportion | Records (approx.) | Purpose |
|-------|------------|---------------------|---------|
| Training | 70% | 14,448 | Model fitting and hyperparameter tuning |
| Validation | 15% | 3,096 | Intermediate evaluation during development |
| Test | 15% | 3,096 | Final unbiased performance assessment |

The test set was held out entirely until final evaluation to prevent optimistic bias. Cross-validation was performed on the combined training and validation sets.

## 6.4 Reproducibility

All random operations used `random_state = 42`. Preprocessing transformers were fit exclusively on training data and applied to validation and test sets to prevent data leakage. The complete pipeline is implemented in modular Python source code (`src/`) orchestrated by `main.py`.

---

\newpage

# CHAPTER 7
# SYSTEM ARCHITECTURE

## 7.1 Overview

The project follows a modular, production-quality architecture separating data handling, preprocessing, modeling, evaluation, visualization, and reporting into distinct components.

**Fig. 6.1: System Architecture of the ML Pipeline**

```
┌─────────────────────────────────────────────────────────────────────┐
│                        DATA INGESTION                               │
│                    data/housing.csv (20,640 rows)                   │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     DATA QUALITY & EDA                              │
│   data_loader.py  │  visualization.py  │  reports/figures/        │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                   CLEANING & FEATURE ENGINEERING                    │
│   preprocessing.py  │  feature_engineering.py                       │
│   • Median Imputation  • rooms_per_household                       │
│   • Deduplication      • bedrooms_per_room                          │
│                        • population_per_household                   │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    PREPROCESSING PIPELINE                           │
│   ColumnTransformer: StandardScaler (numerical)                     │
│                      OneHotEncoder (ocean_proximity)                │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                    ┌──────────┴──────────┐
                    ▼                     ▼
┌──────────────────────────┐  ┌──────────────────────────┐
│   LINEAR REGRESSION      │  │   KNN REGRESSION         │
│   (Macro Hedonic)        │  │   (Hyper-Local Comps)    │
│   modeling.py            │  │   modeling.py            │
│   GridSearchCV:          │  │   GridSearchCV:          │
│   Linear/Ridge/Lasso     │  │   K, metric, weights     │
└────────────┬─────────────┘  └────────────┬─────────────┘
             │                              │
             └──────────────┬───────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      EVALUATION LAYER                               │
│   evaluation.py  │  statistical_testing.py  │  robustness_analysis  │
│   • Metrics  • Repeated CV  • Paired t-test  • Sensitivity analysis │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                        OUTPUT ARTIFACTS                             │
│   models/*.joblib  │  reports/figures/  │  reports/tables/        │
│   reports/results/ │  research_report.md │  AIML_Project_Report.md  │
└─────────────────────────────────────────────────────────────────────┘
```

## 7.2 Module Description

| Module | Responsibility |
|--------|---------------|
| `data_loader.py` | Load CSV, generate data quality reports |
| `preprocessing.py` | Imputation, deduplication, outlier detection, splitting, ColumnTransformer |
| `feature_engineering.py` | Create density and composition features |
| `modeling.py` | Build pipelines, GridSearchCV, save/load models |
| `evaluation.py` | Compute metrics, cross-validation, baseline |
| `visualization.py` | Generate all 16 research figures |
| `statistical_testing.py` | Paired t-test, effect size calculation |
| `robustness_analysis.py` | Multi-configuration sensitivity analysis |
| `utils.py` | Constants, paths, random seeds |
| `main.py` | Orchestrate full 20-phase pipeline |

---

\newpage

# CHAPTER 8
# DATA PREPROCESSING

Data preprocessing transforms raw census data into a format suitable for machine learning algorithms. Each step addresses specific data characteristics and prevents common pitfalls such as data leakage and feature scale distortion.

## 8.1 Missing Value Handling — Median Imputation

**Issue:** The `total_bedrooms` feature contained **207 missing values** (1.00% of records). All other features were complete.

**Solution:** Missing values were imputed using the **median** of `total_bedrooms` (median = 435.0).

**Justification:**
- **Median over mean:** The median is robust to the right-skewed distribution of room counts caused by large block groups in urban areas. The mean would be inflated by high-count outliers.
- **Low missingness:** At 1.00%, listwise deletion would discard 207 informative records unnecessarily.
- **Same-feature imputation:** Bedrooms are most logically estimated from the distribution of bedrooms within the dataset itself.

Imputation statistics were computed exclusively on the training set within the preprocessing pipeline to prevent leakage of test-set information.

## 8.2 Duplicate Handling

Duplicate record analysis identified **0 exact duplicates** in the dataset. No removal was necessary. The deduplication step was retained in the pipeline as a defensive measure for reproducibility.

## 8.3 Outlier Analysis

Outlier detection was performed using two complementary methods:

**IQR Method:** Values beyond Q1 − 1.5×IQR or Q3 + 1.5×IQR were flagged. Notable counts: total_rooms (1,287), total_bedrooms (1,271), median_income (681).

**Z-Score Method:** Values with |z| > 3 were flagged. Counts were lower (e.g., total_rooms: 373), as expected given the IQR method's broader threshold.

**Decision:** Luxury properties with target values capped at $500,001 were **retained**. These represent genuine high-end market behavior (censored observations), not data errors. Removing them would introduce downward bias in model predictions for premium markets. Robustness analysis confirmed model behavior with and without outlier removal (1,071 rows removed in sensitivity test: Linear RMSE = $58,379, KNN RMSE = $54,238).

## 8.4 Categorical Encoding — One-Hot Encoding

The `ocean_proximity` feature contains five categories: `<1H OCEAN`, `INLAND`, `NEAR OCEAN`, `NEAR BAY`, `ISLAND`. 

**OneHotEncoder** was applied because:
- Categories have **no ordinal relationship** — "INLAND" is not quantitatively greater than "NEAR OCEAN."
- One-hot encoding creates binary indicator columns, allowing linear models to assign independent coefficients to each proximity category.
- `handle_unknown="ignore"` ensures graceful handling of unseen categories during prediction.

## 8.5 Feature Scaling — StandardScaler

Numerical features span vastly different ranges: longitude (−124 to −114), median_income (0.5 to 15.0), total_rooms (2 to 39,320). 

**StandardScaler** transforms each feature to zero mean and unit variance:

**z = (x − μ) / σ**

**Justification:**
- **KNN sensitivity:** KNN computes distance-based similarity; unscaled features with large magnitudes (e.g., total_rooms) would dominate distance calculations.
- **Linear model convergence:** While Linear Regression itself is scale-invariant for coefficient interpretation, regularized variants (Ridge, Lasso) benefit from standardized inputs.
- **Empirical comparison:** StandardScaler outperformed MinMaxScaler for KNN (RMSE $56,605 vs $57,059). Linear Regression performance was identical under both scalers (RMSE $67,741).

**Table 8.1: Preprocessing Pipeline Configuration**

| Component | Transformer | Parameters |
|-----------|-------------|------------|
| Numerical (11 features) | SimpleImputer + StandardScaler | strategy="median" |
| Categorical (1 feature) | OneHotEncoder | handle_unknown="ignore" |
| Composition | ColumnTransformer | remainder="drop" |

## 8.6 Data Leakage Prevention

Data leakage occurs when information from the test set inadvertently influences model training, producing optimistically biased performance estimates. The following safeguards were implemented:

1. **Split-before-transform:** Train/validation/test splitting occurred before any preprocessing.
2. **Pipeline-embedded preprocessing:** SimpleImputer and StandardScaler were fit only on training data within a scikit-learn Pipeline, ensuring validation and test sets were transformed using training-derived statistics.
3. **Hyperparameter tuning isolation:** GridSearchCV used inner cross-validation exclusively on training data.
4. **Test set held out:** Final test evaluation occurred once, after all modeling decisions were finalized.

**Table 8.2: Data Split Statistics**

| Set | Proportion | Approximate Size |
|-----|------------|-----------------|
| Training | 70% | 14,448 |
| Validation | 15% | 3,096 |
| Test | 15% | 3,096 |
| **Total** | **100%** | **20,640** |

---

\newpage

# CHAPTER 9
# EXPLORATORY DATA ANALYSIS

## 9.1 Univariate Analysis

Univariate analysis examined the distribution of each numerical feature through histograms, kernel density estimates (KDE), and boxplots (Fig. 9.1).

**Key Observations:**
- `median_house_value` is right-skewed with a sharp spike at $500,001 (censoring cap).
- `median_income` shows moderate right-skew, consistent with income inequality.
- `housing_median_age` is roughly uniform to mildly concentrated in the 30–40 year range.
- `total_rooms`, `total_bedrooms`, `population`, and `households` are heavily right-skewed due to varying block-group sizes.
- `longitude` and `latitude` show multi-modal distributions reflecting California's geographic extent.

## 9.2 Bivariate Analysis

Scatterplots of each feature against `median_house_value` (Fig. 9.2) revealed:

| Feature | Correlation (r) | Strength |
|---------|-----------------|----------|
| median_income | +0.688 | Strong |
| latitude | −0.144 | Weak |
| total_rooms | +0.134 | Weak |
| housing_median_age | +0.106 | Weak |
| households | +0.066 | Very weak |

**median_income** is the dominant linear predictor, explaining the largest share of variance among individual features. Geographic features (latitude, longitude) show weaker linear correlations individually but contribute substantially in combination—suggesting non-linear spatial structure that linear models may underfit.

## 9.3 Geographic Analysis

The geographic scatter plot (Fig. 9.4) maps longitude vs latitude with points colored by median house value:

- **High-value clusters:** San Francisco Bay Area (lat ~37–38°, long ~−122), Southern California coast (Los Angeles, San Diego regions).
- **Coastal premium:** Properties in NEAR OCEAN and NEAR BAY categories command systematically higher values.
- **Inland discount:** Central Valley and inland regions (NEAR INLAND category) show lower values.
- **Spatial heterogeneity:** Clear visual evidence that location effects are non-uniform across California, supporting the alternative hypothesis (H₁).

## 9.4 Multivariate Analysis

The correlation heatmap (Fig. 9.3) and pairplot (Fig. 9.5) revealed:

- Strong intercorrelation among total_rooms, total_bedrooms, population, and households—expected since these are aggregate block-group statistics.
- Feature engineering (per-household metrics) partially mitigates this multicollinearity.
- median_income maintains the strongest unique association with the target after accounting for other features.

---

\newpage

# CHAPTER 10
# MODEL DEVELOPMENT

## 10.1 Baseline Benchmark

Before training ML models, a **DummyRegressor** with strategy = "mean" was evaluated. This baseline predicts the training set mean for all test observations, establishing the minimum performance threshold.

| Metric | Baseline Value |
|--------|---------------|
| MAE | $92,635 |
| RMSE | $117,845 |
| R² | ≈ 0.000 |
| MAPE | 62.17% |

Both Linear Regression and KNN must substantially exceed this baseline to demonstrate learning.

## 10.2 Linear Regression — Macro Hedonic Pricing

### 10.2.1 Working Principle

Linear Regression models the target as a linear combination of input features:

**ŷ = β₀ + β₁x₁ + β₂x₂ + ... + βₚxₚ**

Coefficients β are estimated by minimizing the sum of squared residuals (Ordinary Least Squares):

**min Σ(yᵢ − ŷᵢ)²**

### 10.2.2 Mathematical Foundation

In matrix notation: **β̂ = (XᵀX)⁻¹Xᵀy**, where X is the design matrix and y is the target vector. With regularization (Ridge): **β̂ = (XᵀX + αI)⁻¹Xᵀy**.

### 10.2.3 Assumptions

1. **Linearity** — Relationship between features and target is linear.
2. **Independence** — Observations are independent (violated by spatial autocorrelation).
3. **Homoscedasticity** — Constant error variance.
4. **Normality of residuals** — Residuals are normally distributed.
5. **No multicollinearity** — Features are not perfectly correlated.

### 10.2.4 Advantages

- Direct economic interpretability through coefficient signs and magnitudes.
- Computationally efficient training and prediction.
- Extrapolation capability beyond training data range.
- Well-established statistical inference (confidence intervals, hypothesis tests on coefficients).

### 10.2.5 Limitations

- Cannot capture non-linear feature-target relationships.
- Assumes a single global model for all geographic regions.
- Sensitive to multicollinearity among aggregate features.
- Spatial autocorrelation violates independence assumption.

**Table 10.1: Linear Model Hyperparameter Search Space**

| Model | Hyperparameter | Values Searched |
|-------|---------------|-----------------|
| Linear Regression | — | Default OLS |
| Ridge | alpha | 0.01, 0.1, 1.0, 10.0, 100.0 |
| Lasso | alpha | 0.001, 0.01, 0.1, 1.0, 10.0 |

**Best Model Selected:** Linear Regression (OLS) — no regularization required.

## 10.3 KNN Regression — Hyper-Local Comparable Sales

### 10.3.1 Working Principle

KNN Regression is a **lazy, instance-based** learning algorithm. No explicit training phase occurs; the entire training set is stored. For a query point x, the algorithm:

1. Computes distance to all training instances.
2. Selects the K nearest neighbors.
3. Returns the weighted average of their target values.

With distance weighting: **ŷ = Σ(wᵢyᵢ) / Σ(wᵢ)**, where wᵢ = 1/d(x, xᵢ).

### 10.3.2 Distance-Based Learning

Distance metrics determine neighborhood structure:
- **Euclidean:** d = √Σ(xⱼ − xᵢⱼ)²
- **Manhattan:** d = Σ|xⱼ − xᵢⱼ|

Feature scaling is essential because unscaled features would distort distance calculations.

### 10.3.3 Local Learning Behavior

Each prediction is customized to the local neighborhood of the query point. A property in San Francisco draws comparables from San Francisco; a property in Fresno draws from Fresno. This directly operationalizes the comparable sales approach used by professional appraisers.

### 10.3.4 Advantages

- Captures non-linear relationships and feature interactions without explicit specification.
- Adapts to local market conditions automatically.
- No assumptions about functional form of the price surface.
- Naturally handles spatial heterogeneity.

### 10.3.5 Limitations

- Computationally expensive at prediction time (O(n) per query).
- Cannot extrapolate beyond training data range.
- Sensitive to choice of K and distance metric.
- Poor interpretability — no global coefficients.
- Performance degrades in high-dimensional feature spaces (curse of dimensionality).

**Table 10.2: KNN Model Hyperparameter Search Space**

| Hyperparameter | Values Searched |
|----------------|-----------------|
| n_neighbors (K) | 3, 5, 7, 9, 11, 15, 20 |
| metric | euclidean, manhattan |
| weights | uniform, distance |

**Table 10.3: Best Hyperparameters Selected**

| Model | Parameter | Best Value |
|-------|-----------|------------|
| KNN | n_neighbors | 11 |
| KNN | metric | manhattan |
| KNN | weights | distance |
| Linear | model type | OLS (no regularization) |
| Scaler | method | StandardScaler |

The selection of Manhattan distance suggests that feature-wise absolute differences (robust to individual feature outliers) better capture neighborhood similarity than Euclidean distance. Distance weighting ensures closer comparables exert greater influence on the predicted price. K = 11 balances bias-variance tradeoff: small enough for local adaptation, large enough for stable averaging.

---

\newpage

# CHAPTER 11
# MODEL EVALUATION METRICS

Six metrics were employed to comprehensively evaluate regression performance. Each captures a distinct aspect of prediction quality.

**Table 11.1: Evaluation Metrics — Definitions and Formulas**

| Metric | Formula | Interpretation |
|--------|---------|---------------|
| **MAE** | (1/n) Σ\|yᵢ − ŷᵢ\| | Average absolute error in dollars. Robust to outliers. Lower is better. |
| **MSE** | (1/n) Σ(yᵢ − ŷᵢ)² | Average squared error. Penalizes large errors heavily. Lower is better. |
| **RMSE** | √MSE | Error in same units as target ($). Most interpretable error metric. Lower is better. |
| **R²** | 1 − SS_res/SS_tot | Proportion of variance explained. Range: (−∞, 1]. Higher is better. |
| **Adjusted R²** | 1 − (1−R²)(n−1)/(n−p−1) | R² penalized for number of features. Prevents overfitting inflation. Higher is better. |
| **MAPE** | (100/n) Σ\|yᵢ − ŷᵢ\|/\|yᵢ\| | Average percentage error. Scale-independent. Lower is better. |

Where: yᵢ = actual value, ŷᵢ = predicted value, n = sample size, p = number of features, SS_res = Σ(yᵢ − ŷᵢ)², SS_tot = Σ(yᵢ − ȳ)².

**Interpretation Guidelines for This Study:**
- **RMSE ≈ $56,000–$68,000** on a mean home value of ~$207,000 represents 27–33% error — substantial but economically meaningful for block-group level predictions.
- **R² = 0.77** (KNN) indicates the model explains 77% of price variance — strong for aggregate census data without property-level features.
- **MAPE = 20.8%** (KNN) means predictions are, on average, within ~21% of actual values.

---

\newpage

# CHAPTER 12
# EXPERIMENTAL RESULTS

## 12.1 Baseline Benchmark

**Table 12.1: Baseline Benchmark Results (DummyRegressor)**

| Metric | Value |
|--------|-------|
| MAE | $92,635 |
| RMSE | $117,845 |
| R² | ≈ 0.000 |
| MAPE | 62.17% |

Both models dramatically outperform the baseline, confirming that learned patterns in the features contain substantial predictive information.

## 12.2 Test Set Performance

**Table 12.2: Test Set Performance — Linear vs KNN**

| Metric | Linear Regression | KNN Regression | Improvement (KNN) |
|--------|-------------------|----------------|-------------------|
| MAE | $48,321 | $38,914 | 19.5% lower |
| MSE | $4,588,876,334 | $3,204,117,253 | 30.2% lower |
| **RMSE** | **$67,741** | **$56,605** | **16.4% lower** |
| **R²** | **0.6695 (67.0%)** | **0.7692 (76.9%)** | **+9.9 pp** |
| Adjusted R² | 0.6677 | 0.7680 | +10.0 pp |
| **MAPE** | **27.52%** | **20.81%** | **6.7 pp lower** |

KNN outperforms Linear Regression on every metric. The RMSE reduction of $11,136 per prediction represents meaningful economic value at scale.

## 12.3 Cross-Validation Results

**Table 12.3: Cross-Validation Results (10-Fold × 3 Repeats = 30 Evaluations)**

| Metric | Linear (Mean ± Std) | KNN (Mean ± Std) |
|--------|---------------------|-------------------|
| MAE | $49,511 ± $1,157 | $39,449 ± $1,026 |
| RMSE | $68,676 ± $2,181 | $58,549 ± $1,758 |
| R² | 0.643 ± 0.019 | 0.740 ± 0.013 |

KNN demonstrates both superior mean performance and **lower variance** across folds (RMSE std: $1,758 vs $2,181), indicating greater generalization stability. Linear Regression exhibits higher fold-to-fold variability, suggesting sensitivity to the specific geographic composition of each fold.

## 12.4 Statistical Significance

**Table 12.4: Statistical Significance Test Results (Paired t-test on RMSE)**

| Statistic | Value |
|-----------|-------|
| Test | Paired t-test (30 fold pairs) |
| t-statistic | 33.48 |
| p-value | 9.94 × 10⁻²⁵ (p < 0.001) |
| Significance level (α) | 0.05 |
| **H₀ Decision** | **REJECTED** |
| Cohen's d | 6.11 (large effect) |
| Mean RMSE — Linear | $68,676 |
| Mean RMSE — KNN | $58,549 |
| Practical difference | $10,127 |

The paired t-test conclusively rejects the null hypothesis. The effect size (Cohen's d = 6.11) far exceeds the conventional "large" threshold of 0.8, confirming that the performance difference is not merely statistically significant but practically substantial.

## 12.5 Computational Performance

**Table 12.5: Computational Performance Comparison**

| Dimension | Linear Regression | KNN Regression |
|-----------|-------------------|----------------|
| Training Time | 0.040 s | 0.032 s |
| Prediction Time | 0.004 s | 0.180 s |
| Peak Memory | 6.73 MB | 6.73 MB |

Linear Regression predicts **43× faster** than KNN (0.004 s vs 0.180 s). For deployment scenarios requiring real-time valuation of thousands of properties, this scalability advantage is material despite KNN's superior accuracy.

---

\newpage

# CHAPTER 13
# COMPARATIVE ANALYSIS

**Table 13.1: Comparative Research Matrix**

| Dimension | Linear Regression | KNN Regression | Advantage |
|-----------|-------------------|----------------|-----------|
| MAE | $48,321 | $38,914 | KNN |
| RMSE | $67,741 | $56,605 | KNN |
| R² | 67.0% | 76.9% | KNN |
| Adjusted R² | 66.8% | 76.8% | KNN |
| MAPE | 27.5% | 20.8% | KNN |
| CV Stability (RMSE std) | $2,181 | $1,758 | KNN |
| Training Time | 0.040 s | 0.032 s | Comparable |
| Prediction Time | 0.004 s | 0.180 s | Linear |
| Memory Usage | 6.73 MB | 6.73 MB | Comparable |
| Geographic Sensitivity | Global coefficients | Local neighborhoods | KNN |
| Interpretability | High (coefficients) | Low (black-box) | Linear |
| Scalability | Excellent O(1) predict | Poor O(n) predict | Linear |
| Extrapolation | Yes | No | Linear |
| Local Market Adaptation | Limited | Strong | KNN |
| Robustness | Stable across configs | Sensitive to K | Linear |

**Summary:** KNN dominates predictive accuracy and geographic adaptation. Linear Regression dominates interpretability, prediction speed, and extrapolation capability. The optimal choice depends on the deployment context and the relative importance of accuracy versus transparency and scalability.

---

\newpage

# CHAPTER 14
# RESEARCH DISCUSSION

## 14.1 Why KNN Outperformed Linear Regression

KNN achieved superior performance across all accuracy metrics (R² = 76.9% vs 67.0%; RMSE = $56,605 vs $67,741). Three interrelated factors explain this outcome:

**First, non-linear spatial price surfaces.** California housing prices vary non-linearly with geography. The Bay Area premium is not a simple linear function of latitude and longitude — it emerges from complex interactions among location, income, and ocean proximity. Linear Regression can only approximate these interactions through separate coefficients; KNN captures them implicitly through local neighborhoods.

**Second, neighborhood effects and spatial autocorrelation.** Properties in the same census block group and adjacent groups share unobserved characteristics — school quality, crime rates, walkability, aesthetic appeal — that influence price but are not in the dataset. KNN's local averaging implicitly absorbs these latent neighborhood effects by comparing truly nearby properties. Linear Regression assigns a single coefficient to latitude regardless of whether the property is in Malibu or Modesto.

**Third, feature interactions without explicit specification.** The relationship between median_income and house value likely differs by region: an income of $50,000 implies different purchasing power and housing quality in San Francisco versus Bakersfield. KNN captures such region-specific income effects through local comparables; Linear Regression applies a single global income coefficient ($75,511 per unit increase).

## 14.2 Impact of Geographic Features

Geographic features — latitude, longitude, and ocean_proximity — collectively constitute the most important predictor group after median_income. The linear model assigns substantial coefficients to latitude (−$53,906) and longitude (−$52,991), and ocean proximity dummies range from −$60,534 (INLAND) to +$129,027 (ISLAND).

Geographic error maps (Fig. 12.6) reveal that Linear Regression produces larger errors in transitional zones — areas where coastal premium transitions to inland pricing. KNN errors are more uniformly distributed because local neighborhoods automatically calibrate to the prevailing price level in each region.

## 14.3 Importance of Latitude and Longitude

While individual linear correlations with the target are modest (latitude: r = −0.144), geographic coordinates are indispensable in both models. For KNN, location features are critical distance components — without them, the algorithm could not distinguish San Francisco from San Diego comparables. Permutation importance analysis confirms that shuffling latitude and longitude substantially degrades KNN predictions.

The negative latitude coefficient in the linear model reflects that, after controlling for other features, higher latitudes (Northern California) associate with lower prices — a simplification that masks the Bay Area premium at lat ~37–38°.

## 14.4 Role of Neighborhood Effects

Neighborhood effects — the tendency for nearby properties to share unobserved price-determining characteristics — are the central theoretical mechanism favoring KNN. The comparable sales approach used by professional appraisers exists precisely because neighborhood context matters. KNN operationalizes this: a property's predicted value equals a weighted average of its 11 nearest training neighbors (using Manhattan distance with distance weighting).

Cross-validation stability results support this interpretation: KNN's lower RMSE standard deviation ($1,758 vs $2,181) suggests that local learning provides more consistent generalization across different geographic subsamples of California.

## 14.5 Why Local Learning Was Beneficial

California's housing market is effectively a **collection of local micro-markets** rather than a single unified market. Price per room in Palo Alto bears no simple linear relationship to price per room in Stockton, even when income and housing age are similar. KNN respects this market segmentation by restricting comparisons to feature-space neighbors who, due to geographic features in the distance calculation, are also geographic neighbors.

The optimal K = 11 with distance weighting confirms that a moderate neighborhood size with emphasis on closest comparables best balances local specificity against prediction variance.

## 14.6 Why Linear Regression Struggled with Nonlinear Relationships

Linear Regression assumes a single hyperplane through the feature space. The residual plot (Fig. 12.2) shows systematic patterns — heteroscedasticity and curvature — indicating model misspecification. Errors are larger at both price extremes: affordable inland properties and expensive coastal properties.

Specific limitations observed:
- **Global income coefficient** cannot capture region-specific income-price elasticity.
- **Linear location terms** cannot represent the non-monotonic Bay Area premium (high prices at lat ~37° embedded within generally decreasing prices with latitude).
- **Feature aggregation** at block-group level creates multicollinearity among rooms, bedrooms, population, and households that inflates coefficient variance.

Despite these limitations, Linear Regression still achieves R² = 67.0% — a respectable result demonstrating that the dominant linear signal (especially from median_income) is strong.

## 14.7 Real-Estate Valuation Implications

**For Automated Valuation Models (AVMs):** KNN-based or kNN-hybrid approaches are preferable when predictive accuracy is paramount and the deployment context covers a well-sampled geographic region.

**For Regulatory and Policy Analysis:** Linear hedonic models remain preferred due to coefficient interpretability. Policy makers can directly read the implicit price of ocean proximity or an additional bedroom.

**For Professional Appraisal:** The KNN results validate the comparable sales approach — local similarity-based valuation empirically outperforms global equations on California data. Modern appraisal software that selects and adjusts comparables is algorithmically analogous to KNN.

**For Hybrid Systems:** The optimal production system may combine a global hedonic baseline (Linear Regression) with KNN-based local corrections for properties in heterogeneous markets — a direction for future research.

**Table 14.1: Top Linear Regression Coefficients**

| Rank | Feature | Coefficient ($) | Interpretation |
|------|---------|-----------------|----------------|
| 1 | ocean_proximity_ISLAND | +129,027 | Island premium (n=5, high variance) |
| 2 | median_income | +75,511 | Strongest reliable predictor |
| 3 | ocean_proximity_INLAND | −60,534 | Inland discount |
| 4 | latitude | −53,906 | North-South price gradient |
| 5 | longitude | −52,991 | East-West price gradient |
| 6 | population | −49,423 | Density discount (after controls) |
| 7 | households | +48,804 | Market size proxy |
| 8 | ocean_proximity_NEAR BAY | −27,985 | Relative to reference category |
| 9 | bedrooms_per_room | +12,855 | Layout quality premium |

---

\newpage

# CHAPTER 15
# THREATS TO VALIDITY

## 15.1 Dataset Limitations

The California Housing dataset aggregates information at the **census block-group level**, not individual property level. Block-group medians mask within-group variation — a block group may contain both modest and luxury homes. Property-level features such as square footage, lot size, condition, renovation status, and architectural style are absent. These omissions constrain the ceiling of achievable prediction accuracy for both models.

## 15.2 Geographic Bias

All data originates from California, a state with unique housing market dynamics including stringent zoning regulations, Proposition 13 tax constraints, and extreme coastal demand. Results may not generalize to housing markets with different regulatory, climatic, or economic structures (e.g., Midwest flat markets, Northeast urban cores).

Within California, coastal regions are over-represented (44.3% within one hour of ocean), potentially biasing models toward coastal pricing dynamics.

## 15.3 Temporal Validity

The data reflects **1990 census conditions**. California housing markets have undergone dramatic transformations since then — the dot-com boom, 2008 financial crisis, COVID-19 remote-work migration, and current affordability crises have fundamentally altered price levels and spatial patterns. Models trained on 1990 data cannot capture these temporal dynamics without retraining on contemporary data.

## 15.4 Feature Limitations

The feature set captures demographic and aggregate housing stock characteristics but omits critical valuation factors: school district quality, crime statistics, walkability scores, proximity to transit, view quality, and environmental hazards (earthquake fault lines, wildfire zones). Both models are limited by the information available in the feature set.

## 15.5 Generalization Concerns

KNN cannot extrapolate beyond the training data convex hull. Properties in regions sparsely represented in the training set will receive unreliable predictions based on distant comparables. Linear Regression, while less accurate overall, can produce predictions for feature combinations not observed during training — a meaningful advantage for emerging markets or novel property types.

The capped target variable ($500,001) compresses the luxury market segment, potentially underestimating true premium property values and affecting model calibration at the upper tail.

---

\newpage

# CHAPTER 16
# CONCLUSION

This research project conducted a comprehensive, methodologically rigorous comparison of two competing real-estate valuation philosophies — **Macro Hedonic Pricing (Linear Regression)** and **Hyper-Local Comparable Sales (KNN Regression)** — applied to the California Housing dataset of 20,640 census block-group observations.

## 16.1 Key Findings

1. **KNN Regression significantly outperforms Linear Regression** on all predictive accuracy metrics: R² = 76.9% vs 67.0%, RMSE = $56,605 vs $67,741, MAPE = 20.8% vs 27.5%.

2. **The performance difference is statistically significant** (paired t-test: t = 33.48, p < 0.001, Cohen's d = 6.11), leading to **rejection of the null hypothesis (H₀)**.

3. **Geographic and neighborhood effects** are the primary drivers of KNN's advantage, confirming the alternative hypothesis (H₁) that spatial heterogeneity is captured differently by global and local models.

4. **Linear Regression retains advantages** in interpretability (direct coefficient analysis), prediction speed (43× faster), and extrapolation capability.

5. **Feature engineering and StandardScaler** measurably improved model performance; median imputation for missing bedrooms was appropriate given 1.00% missingness.

## 16.2 Final Verdict

**Hyper-Local Comparable Sales Valuation (KNN Regression) is more effective for California housing price prediction** when the primary objective is predictive accuracy. The 9.9 percentage point improvement in R² and $11,136 reduction in RMSE represent substantial gains that align with the theoretical expectation that California's spatially heterogeneous housing market favors local learning approaches.

However, this verdict is **context-dependent**. For policy analysis requiring transparent coefficient interpretation, for real-time systems requiring sub-millisecond prediction latency, or for markets beyond the training data's geographic coverage, Macro Hedonic Pricing (Linear Regression) remains the pragmatic choice.

The most promising path forward is not the exclusive adoption of either philosophy but their **integration into hybrid valuation systems** that combine global hedonic structure with local comparable-sales corrections.

## 16.3 Contribution

This project demonstrates that framing machine learning algorithm comparison as a test of competing domain theories — rather than a mere benchmarking exercise — produces richer insights with direct implications for real-estate practice, spatial econometrics, and automated valuation system design.

---

\newpage

# CHAPTER 17
# FUTURE SCOPE

## 17.1 Advanced Machine Learning Models

**XGBoost and Gradient Boosting:** Ensemble tree-based methods can capture non-linear relationships while maintaining feature importance interpretability. They may bridge the accuracy gap with KNN while offering better scalability.

**Random Forest Regression:** Bagged decision trees provide robustness to outliers and automatic feature interaction detection without the prediction-time cost of KNN.

## 17.2 Geographic Modeling

**Geographically Weighted Regression (GWR):** Explicitly models spatially varying coefficients, combining hedonic interpretability with local adaptation — a direct hybrid of the two philosophies compared in this study.

**Spatial Cross-Validation:** Standard random splitting may place geographically adjacent block groups in both training and test sets, inflating performance. Spatial block cross-validation would provide more realistic generalization estimates.

**Geographic Clustering:** Pre-clustering block groups into market regions before training region-specific models could improve both KNN comparability and Linear Regression coefficient stability.

## 17.3 Deep Learning Approaches

**Neural Networks with Spatial Embeddings:** Learn latent geographic representations from latitude-longitude pairs, capturing complex spatial price surfaces without hand-crafted features.

**Graph Neural Networks (GNNs):** Model block groups as nodes in a spatial graph, explicitly encoding neighborhood adjacency and enabling message-passing between connected regions.

## 17.4 Hybrid Valuation Systems

The most practical near-term advancement is a **two-stage hybrid model**:
1. **Stage 1:** Linear Regression produces a global hedonic baseline prediction.
2. **Stage 2:** KNN computes a local correction factor based on residuals in the query neighborhood.

This architecture would combine Linear Regression's speed and interpretability with KNN's local accuracy.

## 17.5 Data Enhancements

- Incorporate contemporary data (Zillow, Redfin API) for temporal relevance.
- Add property-level features: square footage, lot size, year built, renovation history.
- Integrate external data: school ratings, crime indices, walkability scores, transit accessibility.
- Address target censoring at $500,001 using Tobit regression or survival models.

---

\newpage

# REFERENCES

1. Anselin, L. (1988). *Spatial Econometrics: Methods and Models*. Dordrecht: Kluwer Academic Publishers.

2. Appraisal Institute. (2013). *The Appraisal of Real Estate* (14th ed.). Chicago: Appraisal Institute.

3. Dubin, R. A. (1988). Estimation of regression coefficients in the presence of spatially autocorrelated error terms. *The Review of Economics and Statistics*, 70(3), 466–474.

4. Malpezzi, S. (2003). Hedonic pricing models: A selective and applied review. *Housing Economics and Public Policy*, 1(1), 67–89.

5. Pace, R. K., & Barry, R. (1997). Sparse spatial autoregressions. *Statistics & Probability Letters*, 33(3), 291–297.

6. Patel, D., & Shah, S. (2017). A study of housing price prediction using machine learning algorithms. *International Journal of Engineering Research and Technology*, 6(12), 818–821.

7. Rosen, S. (1974). Hedonic prices and implicit markets: Product differentiation in pure competition. *Journal of Political Economy*, 82(1), 34–55.

8. Tobler, W. R. (1970). A computer movie simulating urban growth in the Detroit region. *Economic Geography*, 46(sup1), 234–240.

9. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.

10. California Housing Dataset. (1990). Derived from 1990 U.S. Census. Available via Kaggle and scikit-learn datasets.

---

\newpage

# APPENDICES

## Appendix A: Project Directory Structure

```
FAIML/
├── data/housing.csv
├── notebooks/california_housing_research.ipynb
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
│   ├── best_linear_model.joblib
│   ├── best_knn_model.joblib
│   └── preprocessor.joblib
├── reports/
│   ├── figures/ (16 PNG visualizations)
│   ├── tables/ (CSV result tables)
│   ├── results/ (JSON metrics)
│   ├── research_report.md
│   └── AIML_Project_Report.md
├── main.py
├── requirements.txt
└── README.md
```

## Appendix B: Reproducibility Instructions

```bash
pip install -r requirements.txt
python main.py
jupyter notebook notebooks/california_housing_research.ipynb
```

**Fixed Parameters:** random_state = 42, train/val/test = 70/15/15, CV = 10 folds × 3 repeats.

## Appendix C: Hypothesis Test Summary

| Component | Result |
|-----------|--------|
| H₀ | No significant difference between Linear and KNN |
| H₁ | Models differ due to spatial/neighborhood effects |
| Test | Paired t-test on 30 fold RMSE pairs |
| Decision | **Reject H₀** (p < 0.001) |
| Effect Size | Cohen's d = 6.11 (large) |
| Better Model | KNN Regression |

---

<div align="center">

**— END OF REPORT —**

</div>
