# W3D5: Hyperparameter Tuning — GridSearch & RandomSearch

## Objective
Implement and compare SVM and K-Nearest Neighbors (KNN) classification models using hyperparameter tuning techniques.

## Dataset
- Dataset: Breast Cancer Wisconsin Dataset
- Samples: 569
- Features: 30
- Training samples: 455
- Testing samples: 114
- Train-test split: 80:20
- Random state: 42

## Technologies Used
- Python
- NumPy
- Pandas
- Scikit-Learn
- Matplotlib
- Joblib

## Implementation

1. Loaded the Breast Cancer Wisconsin dataset.
2. Split the dataset into training and testing sets using stratified sampling.
3. Applied StandardScaler using Scikit-Learn pipelines.
4. Used GridSearchCV to tune the SVM model.
5. Used RandomizedSearchCV to tune the KNN model.
6. Evaluated both models using accuracy, ROC-AUC, and confusion matrices.
7. Saved the best models and evaluation outputs.

## Model Results

| Metric | SVM | KNN |
|---|---:|---:|
| Best CV Accuracy | 97.58% | 97.14% |
| Test Accuracy | 98.25% | 96.49% |
| ROC-AUC | 99.37% | 97.16% |

## Best Hyperparameters

### SVM — GridSearchCV
- C: 0.1
- Kernel: linear
- Gamma: scale

### KNN — RandomizedSearchCV
- Number of neighbors: 3
- Weights: distance
- Metric: Manhattan

## Conclusion
SVM achieved better test accuracy and ROC-AUC than KNN on this dataset. GridSearchCV and RandomizedSearchCV helped identify suitable hyperparameters for both models.

## Project Structure

```text
DAY05-HYPERPARAMETER-TUNING/
│
├── hyperparameter_tuning.py
├── README.md
├── models/
│   ├── svm_best_model.joblib
│   └── knn_best_model.joblib
│
└── output/
    ├── metrics.txt
    ├── model_comparison.csv
    ├── svm_confusion_matrix.png
    └── knn_confusion_matrix.png
```

## How to Run

From the repository root, activate the virtual environment and run:

```powershell
python WEEK03/DAY05-HYPERPARAMETER-TUNING/hyperparameter_tuning.py
```

## Note
This project is for educational machine-learning practice. It is not intended for medical diagnosis.
