
# W3D2: Logistic Regression & Classification

## Objective
Implement Logistic Regression for binary classification using Scikit-Learn.

## Dataset
Used the built-in Breast Cancer Wisconsin dataset from Scikit-Learn.

- Total samples: 569
- Total features: 30
- Training samples: 455
- Testing samples: 114
- Train-test split: 80:20
- Random state: 42

## Model
- StandardScaler
- Logistic Regression
- Scikit-Learn Pipeline
- Maximum iterations: 5000

## Evaluation Results

| Metric | Result |
|---|---:|
| Accuracy | 0.9825 |
| 5-Fold CV Accuracy | 0.9802 |
| CV Standard Deviation | 0.0128 |
| ROC-AUC | 0.9954 |

## Confusion Matrix

```text
[[41  1]
 [ 1 71]]
```

## Generated Files

- `output/classification_report.txt`
- `output/confusion_matrix.png`
- `output/roc_curve.png`
- `output/metrics.txt`
- `output/execution_output.txt`
- `models/logistic_regression_model.joblib`

## Run Instructions

Install dependencies:

```powershell
pip install -r WEEK03/DAY02-LOGISTIC-REGRESSION/requirements.txt
```

Run the program from the repository root:

```powershell
python WEEK03/DAY02-LOGISTIC-REGRESSION/logistic_regression.py
```

## Additional Concepts

See `CLASSIFICATION_CONCEPTS.md` for explanations of:

- Sigmoid function
- Decision boundary
- Binary classification
- Multi-class classification

## Conclusion

The Logistic Regression model achieved 98.25% test accuracy and 0.9954 ROC-AUC on the selected test split. Five-fold cross-validation achieved 98.02% mean accuracy.

These results indicate strong performance on this dataset, but do not guarantee equivalent performance on new clinical data.
