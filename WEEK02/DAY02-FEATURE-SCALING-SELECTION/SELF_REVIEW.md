# W2D2 – Self Review

## Completed Tasks

- [x] Loaded the student performance dataset.
- [x] Checked missing values.
- [x] Applied StandardScaler.
- [x] Applied MinMaxScaler.
- [x] Applied RobustScaler.
- [x] Applied Normalizer.
- [x] Generated scaling distribution plots.
- [x] Applied SelectKBest with f_classif.
- [x] Applied SelectKBest with chi2.
- [x] Compared feature rankings.
- [x] Applied RFE with Logistic Regression.
- [x] Selected the top five features using RFE.
- [x] Saved CSV results and PNG visualizations.
- [x] Created project documentation.

## Learning Outcomes

1. Learned how different scaling techniques transform numerical features.
2. Understood why RobustScaler is less sensitive to outliers.
3. Learned the difference between f_classif and chi2.
4. Understood how Recursive Feature Elimination selects important features.

## Challenges

The dataset contains only 10 records. Some encoded features perfectly separate the target classes, causing infinite f_classif scores and a runtime warning.

## Improvement

Use a larger and more representative dataset for more reliable feature selection and model evaluation.

## Final Status

W2D2 implementation and documentation completed.