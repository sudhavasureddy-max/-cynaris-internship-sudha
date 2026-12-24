import numpy as np
import pandas as pd

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

data = load_diabetes()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")

def run_diabetes_regression():

    print("=" * 50)
    print("DATASET INFORMATION")
    print("=" * 50)

    print("Dataset Shape:", X.shape)
    print("Target Shape:", y.shape)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("\nTRAIN TEST SPLIT")
    print("Training Records:", len(X_train))
    print("Testing Records:", len(X_test))

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print("\nMODEL EVALUATION")
    print("MSE:", round(mse, 2))
    print("RMSE:", round(rmse, 2))
    print("Test R2 Score:", round(r2, 2))

    cv_scores = cross_val_score(
        model, X_train, y_train, cv=5, scoring="r2"
    )

    print("\n5-FOLD CROSS-VALIDATION")

    for fold, score in enumerate(cv_scores, start=1):
        print(f"Fold {fold} R2 Score: {score:.4f}")

    print("Average CV R2 Score:", round(cv_scores.mean(), 2))
    print("CV Standard Deviation:", round(cv_scores.std(), 3))

    print("\nMODEL PERFORMANCE COMPARISON")
    print("Test R2 Score:", round(r2, 3))
    print("CV Mean R2 Score:", round(cv_scores.mean(), 3))

    print("\nProgram executed successfully!")


if __name__ == "__main__":
    run_diabetes_regression()