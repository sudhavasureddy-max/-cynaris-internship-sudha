# W3D4: SVM & KNN — When to Use What

## 1. Objective

Implement Support Vector Machine (SVM) and K-Nearest Neighbors (KNN) classification algorithms using Scikit-Learn. Tune their hyperparameters, evaluate their performance, and compare the results to identify the better-performing model.

## 2. Dataset

**Dataset:** Breast Cancer Wisconsin Dataset

- Total samples: 569
- Total features: 30
- Classes: Malignant and Benign
- Training samples: 455
- Testing samples: 114
- Train-test split: 80:20
- Random state: 42
- Missing values: 0

## 3. Technologies Used

- Python
- NumPy
- Pandas
- Scikit-Learn
- Matplotlib
- Joblib

## 4. Project Structure

```text
DAY04-SVM-KNN/
│
├── svm_knn.py
├── README.md
├── SELF_REVIEW.md
│
├── models/
│   ├── svm_model.joblib
│   └── knn_model.joblib
│
└── output/
    ├── metrics.txt
    ├── model_comparison.csv
    ├── svm_confusion_matrix.png
    ├── knn_confusion_matrix.png
    └── roc_comparison.png
```

## 5. Implementation

1. Loaded the Breast Cancer Wisconsin dataset.
2. Checked the dataset shape, target classes, and missing values.
3. Divided the dataset into training and testing sets using stratified sampling.
4. Applied StandardScaler to features using Scikit-Learn pipelines.
5. Implemented an SVM classifier.
6. Implemented a KNN classifier.
7. Used GridSearchCV with 5-fold StratifiedKFold cross-validation for hyperparameter tuning.
8. Evaluated both models using test accuracy, balanced accuracy, ROC-AUC, classification reports, and confusion matrices.
9. Generated model comparison and ROC curves.
10. Saved the trained models and evaluation results using Joblib and file outputs.

## 6. Hyperparameter Tuning

### SVM

Parameters tested:

- C: 0.1, 1, 10, 100
- Kernel: Linear and RBF
- Gamma: Scale and Auto

Best parameters:

```python
{
    'model__C': 0.1,
    'model__gamma': 'scale',
    'model__kernel': 'linear'
}
```

Cross-validation accuracy: **97.58%**

### KNN

Parameters tested:

- Number of neighbors: 3, 5, 7, 9, 11
- Weights: Uniform and Distance
- Metric: Euclidean and Manhattan

Best parameters:

```python
{
    'model__metric': 'manhattan',
    'model__n_neighbors': 3,
    'model__weights': 'uniform'
}
```

Cross-validation accuracy: **97.14%**

## 7. Model Evaluation Results

| Metric | SVM | KNN |
|---|---:|---:|
| CV Accuracy | 97.58% | 97.14% |
| Test Accuracy | 98.25% | 96.49% |
| Balanced Accuracy | 98.12% | 95.73% |
| ROC-AUC | 99.37% | 97.14% |

## 8. Best Model Selection

SVM performed better than KNN on the held-out test dataset.

- SVM test accuracy: 98.25%
- SVM ROC-AUC: 99.37%
- KNN test accuracy: 96.49%
- KNN ROC-AUC: 97.14%

Therefore, SVM was selected as the better-performing model for this experiment.

## 9. Output Files

### Trained Models

- `models/svm_model.joblib`
- `models/knn_model.joblib`

### Evaluation Evidence

- `output/metrics.txt`
- `output/model_comparison.csv`
- `output/svm_confusion_matrix.png`
- `output/knn_confusion_matrix.png`
- `output/roc_comparison.png`

## 10. How to Run

Activate the project virtual environment and run the following command from the repository root:

```powershell
python WEEK03/DAY04-SVM-KNN/svm_knn.py
```

The script trains and evaluates both classifiers and saves the models and evaluation outputs.

## 11. Conclusion

Both SVM and KNN achieved good classification performance on the Breast Cancer Wisconsin dataset.

SVM achieved higher test accuracy and ROC-AUC than KNN. Feature scaling and hyperparameter tuning helped the models achieve strong results.

## 12. Limitations

- Results are based on one train-test split.
- The dataset is relatively small.
- Performance may differ on other datasets.
- Hyperparameter tuning results depend on the selected parameter grid.
- This is an educational machine learning project and is not intended for clinical diagnosis.

## 13. Future Improvements

- Evaluate the models on additional datasets.
- Explore a wider range of hyperparameters.
- Perform repeated cross-validation.
- Compare additional classification algorithms.
- Improve model monitoring and experiment tracking.

## 14. Final Status

- [x] Dataset loading and preprocessing completed.
- [x] SVM and KNN models implemented.
- [x] Hyperparameter tuning completed.
- [x] Model evaluation completed.
- [x] Trained models saved.
- [x] Evaluation plots and metrics saved.
- [x] README documentation completed.
- [x] Self-review completed.