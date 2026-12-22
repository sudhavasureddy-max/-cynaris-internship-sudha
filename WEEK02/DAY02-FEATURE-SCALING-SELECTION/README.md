# W2D2 – Feature Scaling & Selection

## Project Overview
This project demonstrates feature scaling and feature selection techniques using Python, Pandas, NumPy, Matplotlib, Seaborn, and Scikit-learn.

## Dataset
- File: `student_performance.csv`
- Records: 10
- Columns: 7
- Missing values: 0

## Tasks Completed

### 1. Feature Scaling
Applied four scaling techniques:
- StandardScaler
- MinMaxScaler
- RobustScaler
- Normalizer

Generated before-and-after distribution plots.

### 2. Feature Selection
Applied:
- SelectKBest with f_classif
- SelectKBest with chi2
- Recursive Feature Elimination (RFE) with Logistic Regression

### 3. Results
RFE selected five features:
- Study_Hours
- Attendance
- Previous_Score
- Gender_Female
- Study_Method_Offline

The f_classif and chi2 methods produced different feature rankings because they use different statistical tests.

### 4. Important Observations
- StandardScaler transforms features using the mean and standard deviation.
- MinMaxScaler scales values to a range of 0 to 1.
- RobustScaler uses the median and interquartile range, making it less sensitive to outliers.
- Normalizer scales each row independently.
- f_classif compares differences between class means.
- chi2 measures association between non-negative features and class labels.
- RFE recursively removes less important features based on the estimator.

### 5. Dataset Limitation
The dataset contains only 10 records. Some encoded features perfectly separate the target classes, resulting in infinite f_classif scores and a runtime warning. Therefore, these feature rankings are educational results and should not be treated as reliable conclusions for real-world prediction.

## Output Files

- `scaling_distributions.png`
- `f_classif_features.png`
- `chi2_features.png`
- `standardscaler_results.csv`
- `minmaxscaler_results.csv`
- `robustscaler_results.csv`
- `normalizer_results.csv`
- `f_classif_results.csv`
- `chi2_results.csv`
- `feature_ranking_comparison.csv`
- `rfe_results.csv`

## Technologies Used
- Python 3.11
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn

## How to Run

```bash
python feature_scaling_selection.py
```

## Conclusion
This project demonstrates different feature scaling methods and compares statistical feature selection techniques with RFE. It helps understand how preprocessing and feature selection prepare data for machine learning.