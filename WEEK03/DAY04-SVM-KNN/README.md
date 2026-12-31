# W3D4: SVM & KNN — When to Use What

## Objective
Implement Support Vector Machine (SVM) and K-Nearest Neighbors (KNN) classification models using Scikit-Learn and compare their performance.

## Dataset
- Breast Cancer Wisconsin dataset
- Total samples: 569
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
2. Checked missing values.
3. Split the dataset into training and testing sets.
4. Applied StandardScaler using Scikit-Learn pipelines.
5. Trained SVM and KNN classifiers.
6. Used GridSearchCV with 5-fold StratifiedKFold cross-validation.
7. Evaluated both models using accuracy, balanced accuracy, ROC-AUC, classification reports and confusion matrices.
8. Saved trained models and evaluation outputs.

## Model Results

| Metric | SVM | KNN |
|---|---:|---:|
| CV Accuracy | 97.58% | 97.14% |
| Test Accuracy | 98.25% | 96.49% |
| Balanced Accuracy | 98.12% | 95.73% |
| ROC-AUC | 99.37% | 97.14% |

## Best Model
SVM achieved the highest test accuracy of 98.25% and ROC-AUC of 99.37% on the held-out test set.

## Output Files
- `output/model_comparison.csv`
- `output/metrics.txt`
- `output/svm_confusion_matrix.png`
- `output/knn_confusion_matrix.png`
- `output/roc_comparison.png`
- `models/svm_model.joblib`
- `models/knn_model.joblib`

## How to Run

```powershell
python WEEK03/DAY04-SVM-KNN/svm_knn.py
```

## Conclusion
Both SVM and KNN performed well on the Breast Cancer Wisconsin dataset. SVM performed better on this test split. Feature scaling and hyperparameter tuning helped improve model performance.

## Limitations
- Results are based on one train-test split.
- The dataset is relatively small.
- Model performance on other datasets may differ.
- This is an educational classification project, not a clinical diagnostic tool.