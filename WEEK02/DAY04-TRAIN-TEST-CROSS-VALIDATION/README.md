# Train-Test Split and Cross-Validation

## Objective

To understand how to split a dataset into training and testing sets and evaluate a machine learning model using cross-validation.

## Dataset

- Dataset: Diabetes Dataset
- Source: Scikit-learn built-in dataset
- Total records: 442
- Features: 10

## Tasks Completed

- Loaded the Diabetes dataset.
- Separated input features and target values.
- Split the dataset into 80% training and 20% testing data.
- Trained a Linear Regression model.
- Evaluated the model using MSE, RMSE, and R2 Score.
- Applied 5-Fold Cross-Validation on the training data.
- Calculated the average cross-validation score.
- Calculated the standard deviation of cross-validation scores.
- Compared test performance with cross-validation performance.

## Train-Test Split

- Training Records: 353
- Testing Records: 89
- Test Size: 20%
- Random State: 42

## Model Evaluation Results

| Metric | Result |
|---|---:|
| Mean Squared Error (MSE) | 2900.19 |
| Root Mean Squared Error (RMSE) | 53.85 |
| Test R2 Score | 0.453 |

## 5-Fold Cross-Validation Results

| Fold | R2 Score |
|---|---:|
| Fold 1 | 0.5476 |
| Fold 2 | 0.3612 |
| Fold 3 | 0.5048 |
| Fold 4 | 0.6177 |
| Fold 5 | 0.2149 |

- Average CV R2 Score: 0.449
- CV Standard Deviation: 0.144

## Model Performance Comparison

| Evaluation | R2 Score |
|---|---:|
| Test Set | 0.453 |
| Cross-Validation Average | 0.449 |

The test score and average cross-validation score are close, indicating reasonably consistent model performance.

## How to Run

Run the following command from the project root folder:

```bash
python WEEK02/DAY04-TRAIN-TEST-CROSS-VALIDATION/train_test_split_cv.py
```

## Conclusion

This project demonstrates train-test splitting, Linear Regression, model evaluation, and 5-Fold Cross-Validation using Scikit-learn. The model was evaluated using MSE, RMSE, R2 Score, average cross-validation score, and standard deviation.

## Tools Used

- Python
- NumPy
- Pandas
- Scikit-learn