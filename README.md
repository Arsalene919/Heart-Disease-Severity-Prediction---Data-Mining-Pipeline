# Heart Disease Severity Prediction — Data Mining Pipeline

**Author:** Arsalene Khachmadi

A full end-to-end data mining pipeline for predicting **heart disease severity** (multi-class: 0–4) across four hospital datasets. The project covers exploratory data analysis, preprocessing, feature engineering, model training, evaluation, and SHAP-based explainability.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Dataset](#dataset)
3. [Pipeline Structure](#pipeline-structure)
4. [Feature Engineering](#feature-engineering)
5. [Models](#models)
6. [Results](#results)
7. [Explainability](#explainability)
8. [Clinical Insights](#clinical-insights)
9. [Limitations & Future Work](#limitations--future-work)
10. [Requirements](#requirements)
11. [Usage](#usage)
12. [Generated Figures](#generated-figures)

---

## Project Overview

This pipeline predicts the **severity** of heart disease using clinical data from four hospital sites (Cleveland, Hungarian, Switzerland, Long Beach VA). Rather than a binary healthy/sick classification, the target is a 5-class ordinal severity scale:

| Class | Label       |
|-------|-------------|
| 0     | No Disease  |
| 1     | Mild        |
| 2     | Moderate    |
| 3     | Severe      |
| 4     | Very Severe |

> Classes 3 and 4 are merged during modelling due to insufficient samples in the Very Severe category.

---

## Dataset

- **Sources:** UCI Heart Disease datasets from 4 hospital sites
  - Cleveland (n=303)
  - Hungarian (n=294)
  - Switzerland (n=123)
  - Long Beach VA (n=200)
- **Combined:** ~920 patients, 14 clinical features + hospital label

### Features

| Feature    | Description |
|------------|-------------|
| `Age`      | Patient age (years) |
| `Sex`      | 1 = Male, 0 = Female |
| `cp`       | Chest pain type (0–3) |
| `trestbps` | Resting blood pressure (mm Hg) |
| `chol`     | Serum cholesterol (mg/dl) |
| `fbs`      | Fasting blood sugar > 120 mg/dl (1/0) |
| `restecg`  | Resting ECG results (0–2) |
| `thalach`  | Maximum heart rate achieved |
| `exang`    | Exercise-induced angina (1/0) |
| `oldpeak`  | ST depression induced by exercise |
| `slope`    | Slope of peak exercise ST segment |
| `ca`       | Number of major vessels (0–3) |
| `thal`     | Thalassemia type (0–2) |
| `target`   | Severity class (0–4) |

---

## Pipeline Structure

```
1. Data Loading & Setup
   └── Load 4 hospital CSVs, merge, harmonise columns

2. Exploratory Data Analysis (EDA)
   ├── Target & age distribution
   ├── Hospital-level severity profiles
   ├── Missing value heatmap per hospital
   ├── Continuous & categorical feature distributions
   ├── Correlation analysis (Pearson + ANOVA)
   ├── Outlier analysis
   └── Radar & pairplot profiles

3. Data Preprocessing
   ├── Per-hospital mode imputation (avoids cross-site contamination)
   ├── Winsorization (fitted on train set only)
   └── RobustScaler

4. Feature Engineering & Selection
   ├── 6 domain-informed engineered features
   └── SelectKBest (Mutual Information, k=12)

5. Model Training
   └── 8 classifiers with SMOTE inside pipeline + class weighting

6. Evaluation
   ├── CV AUC, Test AUC, Accuracy, Macro-F1
   ├── Confusion matrices
   └── Per-hospital generalisation analysis

7. Interpretability
   ├── Tree-based feature importance (RF, GB, XGBoost)
   ├── SHAP summary & bar plots
   └── SHAP force plot (single patient)

8. Clinical Insights & Conclusions
   ├── Risk stratification
   └── Model confidence distribution
```

---

## Feature Engineering

Six domain-informed features were constructed:

| Feature              | Description |
|----------------------|-------------|
| `age_thalach_ratio`  | Age divided by max heart rate, which captures cardiovascular efficiency relative to age |
| `hr_efficiency`      | Max heart rate relative to age-predicted maximum (220 − age) |
| `bp_chol_risk`       | Combined blood pressure and cholesterol risk score |
| `chest_pain_asym`    | Binary flag for asymptomatic chest pain (cp=0), paradoxically the highest-risk type |
| `exang_oldpeak_risk` | Interaction of exercise angina and ST depression — strongest engineered predictor |
| `hospital_enc`       | Ordinal encoding of hospital origin — found to be the single most impactful SHAP feature |

> `chest_pain_asym` and `exang_oldpeak_risk` outperformed several original features in mutual information scoring.

---

## Models

Eight classifiers were trained and evaluated using stratified 5-fold cross-validation, SMOTE oversampling (inside the pipeline to prevent leakage), and macro-averaged metrics to handle class imbalance:

- Logistic Regression
- Ordinal Logistic Regression (`mord.LogisticAT`)
- K-Nearest Neighbours
- Naive Bayes
- Support Vector Machine
- Random Forest
- Gradient Boosting
- **AdaBoost** ✅ *(best Macro-F1)*
- **XGBoost** ✅ *(close second)*

---

## Results

| Model               | Test AUC | Test Acc | Macro-F1 |
|---------------------|----------|----------|----------|
| Logistic Regression | **0.808** (CV) | — | — |
| AdaBoost            | —        | —        | **0.500** |
| XGBoost             | —        | —        | 0.496    |

> Macro-F1 and AUC are the primary metrics given multi-class imbalance.
> Moderate vs. Severe separation is the hardest classification boundary.

---

## Explainability

SHAP analysis on the best tree-based model revealed:

1. **`hospital_enc`** : dominant feature by mean |SHAP|, nearly double the next feature. Confirms hospital origin is an active confound absorbed by the model, not merely metadata.
2. **`Age`** : strong clinical predictor with clear directional effect.
3. **`ca`** : number of major vessels; high values push toward higher severity.
4. **`hr_efficiency`** : engineered feature outperforming raw `thalach`.
5. **`exang_oldpeak_risk`** : top engineered risk signal; exercise stress combination is the strongest individual driver in force plots.

---

## Clinical Insights

- **Max heart rate (`thalach`)** is the strongest protective factor; higher values strongly associated with no disease.
- **ST depression (`oldpeak`) and exercise angina (`exang`)** are the top indicators of disease presence.
- **Asymptomatic chest pain (`cp=0`)** is paradoxically the most dangerous type — patients with no symptoms had the highest disease rate.
- **Age** is a moderate predictor on its own; the engineered `age_thalach_ratio` captures the clinical interaction more powerfully.
- **Number of major vessels (`ca`)** is a critical structural indicator of severity.
- **Hospital site** introduces significant population-level bias — models trained on one site generalise poorly to others without domain adaptation.

---

## Limitations & Future Work

**Limitations:**
- Combined dataset (~920 patients) is relatively small for a 4-class problem.
- Switzerland and VA Long Beach have extreme missingness in `slope`, `ca`, and `thal`.
- `hospital_enc` dominating SHAP importance indicates site-specific pattern learning, limiting generalisability.

**Future Work:**

1. **Ordinal Classification** : use `mord.LogisticAT` to explicitly encode the ordered nature of severity classes and penalise large-gap misclassifications more than adjacent-class errors.
2. **Federated / Multi-site Learning** : train per-hospital models and ensemble predictions to reduce site-specific bias.
3. **Hyperparameter Tuning** : systematic GridSearchCV or Bayesian optimisation for XGBoost and Random Forest.
4. **Advanced Feature Selection** : LASSO regularisation and permutation importance in place of Mutual Information with fixed k.
5. **LLM-based Data Augmentation** : generate synthetic, medically coherent patient records using prompt engineering to supplement rare severity classes.
6. **External Validation** : validate on independent datasets from different geographic regions before any clinical deployment.

---

## Requirements

```
numpy
pandas
matplotlib
seaborn
scipy
scikit-learn
imbalanced-learn
xgboost
mord
shap
```

Install with:

```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn imbalanced-learn xgboost mord shap
```

---

## Usage

The notebook is designed to run on **Google Colab** with data files stored in Google Drive.

1. Mount Google Drive:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```

2. Place the four hospital data files in the root of your Google Drive:
   - `processed.cleveland.data`
   - `processed.hungarian.data`
   - `processed.switzerland.data`
   - `processed.va.data`

3. Run all cells in order: the pipeline is fully sequential from data loading through to clinical conclusions.

---

## Generated Figures

The pipeline outputs the following plots:

| File | Description |
|------|-------------|
| `target_distribution.png` | Class distribution pie chart + age histogram by severity |
| `hospital_target_dist.png` | Severity distribution per hospital |
| `missing_by_hospital.png` | Missing value heatmap per feature per hospital |
| `hospital_profile.png` | Hospital-level disease rate, mean severity, severe case rate |
| `continuous-features.png` | Continuous feature distributions |
| `continuous_features_pearson.png` | Pearson correlation of continuous features |
| `categorical_features.png` | Categorical feature distributions |
| `correlation.png` | Full correlation heatmap |
| `fig_radar_profile.png` | Radar chart of average clinical profiles |
| `fig_pairplot.png` | Pairplot of key features |
| `fig_boxplots.png` | Boxplots of features by severity |
| `outlier_analysis.png` | Outlier visualisation |
| `feature_selection.png` | Mutual information scores |
| `fig_model_comparison.png` | Model performance comparison |
| `fig_best_model_eval.png` | Confusion matrix + ROC for best model |
| `feature_importance.png` | Feature importance (RF, GB, XGBoost) |
| `shap_summary_plot.png` | SHAP beeswarm summary plot |
| `shap_mean_absolute_value.png` | Mean |SHAP| bar chart |
| `shap_force_plot.png` | Single patient SHAP force plot |
| `risk_stratification.png` | Predicted severity distribution + model confidence |