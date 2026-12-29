# W3D2: Logistic Regression & Classification

## Objective
Implement Logistic Regression using Scikit-Learn to perform binary classification.

## Dataset
Used the built-in Breast Cancer dataset from Scikit-Learn.

- Total samples: 569
- Total features: 30
- Training samples: 455
- Testing samples: 114
- Train-test split: 80:20
- Random state: 42

## Model
- Logistic Regression
- StandardScaler for feature scaling
- Maximum iterations: 5000

## Evaluation Results

- Accuracy: 98.25%
- Confusion Matrix:

```text
[[41  1]
 [ 1 71]]
```

## Output Files
- `output/classification_report.txt`
- `output/confusion_matrix.png`
- `output/execution_output.txt`

## How to Run

```powershell
python WEEK03/DAY02-LOGISTIC-REGRESSION/logistic_regression.py
```

## Conclusion
The Logistic Regression model achieved 98.25% accuracy on the held-out test set. The confusion matrix and classification report were generated successfully.