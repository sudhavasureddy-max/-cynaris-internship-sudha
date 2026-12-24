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
- Applied 5-Fold Cross-Validation.
- Calculated the average cross-validation score.

## Results

| Metric | Result |
|---|---:|
| Training Records | 353 |
| Testing Records | 89 |
| MSE | 2900.19 |
| RMSE | 53.85 |
| Test R2 Score | 0.45 |
| Average CV R2 Score | 0.45 |

## Cross-Validation Results

The model was evaluated using 5-Fold Cross-Validation.

| Fold | R2 Score |
|---|---:|
| Fold 1 | 0.5476 |
| Fold 2 | 0.3612 |
| Fold 3 | 0.5048 |
| Fold 4 | 0.6177 |
| Fold 5 | 0.2149 |

Average Cross-Validation R2 Score: 0.45

## How to Run

Run the following command from the project root folder:

```bash
python WEEK02/DAY04-TRAIN-TEST-CROSS-VALIDATION/train_test_split_cv.py
```

## Conclusion

The project demonstrates how train-test splitting helps evaluate a model on unseen data and how 5-Fold Cross-Validation provides a more reliable view of model performance across different data splits.