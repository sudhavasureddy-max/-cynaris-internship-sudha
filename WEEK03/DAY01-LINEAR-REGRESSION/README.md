# W3D1: Linear Regression with Scikit-Learn

## Objective
Train and evaluate Linear Regression, Ridge Regression, and Lasso Regression using Scikit-Learn.

## Dataset
Used the built-in Diabetes dataset from Scikit-Learn.

- Source: Scikit-Learn `load_diabetes()` dataset.
- Total samples: 442
- Total features: 10
- Training data: 80%
- Testing data: 20%
- Random state: 42

## Models Implemented
1. Linear Regression
2. Ridge Regression
3. Lasso Regression

## Model Evaluation

| Model | MSE | RMSE | MAE | R² |
|---|---:|---:|---:|---:|
| Linear Regression | 2900.1936 | 53.8534 | 42.7941 | 0.4526 |
| Ridge | 3077.4159 | 55.4745 | 46.1389 | 0.4192 |
| Lasso | 2798.1935 | 52.8980 | 42.8544 | 0.4719 |

## Best Model
Lasso achieved the best test-set results among the three models, with the lowest RMSE (52.8980) and highest R² (0.4719).

## Generated Outputs
- `output/model_comparison.csv`
- `output/linear_regression_coefficients.csv`
- `output/predicted_vs_actual.png`
- `output/residuals.png`
- `output/execution_output.txt`

## Technologies Used
- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-Learn

## Installation

Install the required libraries:

```powershell
python -m pip install numpy pandas matplotlib scikit-learn
```

## How to Run

```powershell
python WEEK03/DAY01-LINEAR-REGRESSION/linear_regression.py
```

## Conclusion
Trained and compared three regression models. Evaluated their performance using MSE, RMSE, MAE, and R². Generated coefficient data, a model comparison table, and evaluation plots.