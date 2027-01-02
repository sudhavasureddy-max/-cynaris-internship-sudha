# W3D3: Decision Trees & Random Forests

## Objective
Implement, tune, and compare Decision Tree and Random Forest classification models using Scikit-Learn.

## Dataset
- Dataset: Breast Cancer Wisconsin
- Total samples: 569
- Features: 30
- Training samples: 455
- Testing samples: 114
- Train-test split: 80:20
- Random state: 42
- Stratified splitting was used to maintain class distribution.

## Models Implemented
1. Decision Tree Classifier
2. Random Forest Classifier

Both models were tuned using GridSearchCV with 5-fold stratified cross-validation.

## Concepts Covered
- Gini Impurity
- Entropy
- Information Gain
- Decision Tree splitting
- Overfitting and tree depth
- Random Forest
- Hyperparameter tuning
- Cross-validation
- Confusion Matrix
- ROC-AUC

## Model Results

| Metric | Decision Tree | Random Forest |
|---|---:|---:|
| Cross-validation accuracy | 93.85% | 96.48% |
| Training accuracy | 97.58% | 100.00% |
| Test accuracy | 90.35% | 95.61% |
| Balanced accuracy | 90.38% | 95.04% |
| ROC-AUC | 93.58% | 99.24% |

## Best Parameters

**Decision Tree**
- Criterion: Gini
- Maximum depth: 5
- Minimum samples split: 2
- Minimum samples leaf: 4

**Random Forest**
- Number of estimators: 100
- Maximum depth: 10
- Maximum features: log2
- Minimum samples split: 2
- Minimum samples leaf: 1

## Overfitting Check
- Decision Tree train-test accuracy gap: 7.23%.
- Random Forest train-test accuracy gap: 4.39%.
- Random Forest performed better on the held-out test set.
- The Random Forest training accuracy is 100%, so some overfitting may remain.

## Generated Files
- output/metrics.txt
- output