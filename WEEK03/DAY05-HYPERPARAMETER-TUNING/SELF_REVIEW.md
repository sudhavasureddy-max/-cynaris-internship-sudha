# W3D5 Self-Review: Hyperparameter Tuning

## Checklist

- [x] Loaded the Breast Cancer Wisconsin dataset.
- [x] Split data into training and testing sets.
- [x] Applied feature scaling using StandardScaler.
- [x] Implemented SVM classification.
- [x] Applied GridSearchCV for SVM hyperparameter tuning.
- [x] Implemented KNN classification.
- [x] Applied RandomizedSearchCV for KNN hyperparameter tuning.
- [x] Evaluated both models using test accuracy and ROC-AUC.
- [x] Generated confusion matrix plots.
- [x] Saved trained models using Joblib.
- [x] Saved evaluation metrics and model comparison.
- [x] Documented the project in README.md.

## Results

- SVM test accuracy: 98.25%
- KNN test accuracy: 96.49%
- Best-performing model: SVM

## Challenges

Understanding the hyperparameter search process and selecting suitable parameter values for SVM and KNN.

## How I Solved Them

Used GridSearchCV and RandomizedSearchCV with cross-validation to compare different parameter combinations and select the best configurations.

## Future Improvements

- Test additional hyperparameter combinations.
- Add automated unit tests.
- Improve model evaluation and documentation.

## Final Status

The implementation ran successfully, and the trained models and evaluation outputs were saved.