
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

base_dir = Path(__file__).resolve().parent
output_dir = base_dir / "output"
output_dir.mkdir(exist_ok=True)

data = load_diabetes(as_frame=True)

X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=0.1, max_iter=10000)
}

results = []
predictions = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    predictions[name] = y_pred

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    results.append({
        "Model": name,
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2
    })

    print(f"\n{name}")
    print(f"MSE: {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"R2: {r2:.4f}")

results_df = pd.DataFrame(results)
results_df.to_csv(output_dir / "model_comparison.csv", index=False)

linear_model = models["Linear Regression"]

coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": linear_model.coef_
})

coefficients.to_csv(
    output_dir / "linear_regression_coefficients.csv",
    index=False
)

print("\nLinear Regression Intercept:", linear_model.intercept_)
print("\nLinear Regression Coefficients:")
print(coefficients.to_string(index=False))

plt.figure(figsize=(8, 6))
plt.scatter(
    y_test,
    predictions["Linear Regression"],
    label="Predictions"
)
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linestyle="--",
    label="Perfect Prediction"
)
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Linear Regression: Actual vs Predicted")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(output_dir / "predicted_vs_actual.png")
plt.close()

residuals = y_test - predictions["Linear Regression"]

plt.figure(figsize=(8, 6))
plt.scatter(
    predictions["Linear Regression"],
    residuals,
    label="Residuals"
)
plt.axhline(y=0, linestyle="--", label="Zero Error")
plt.xlabel("Predicted Values")
plt.ylabel("Residuals")
plt.title("Linear Regression: Residual Plot")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(output_dir / "residuals.png")
plt.close()

print("\nModel comparison:")
print(results_df.to_string(index=False))
print("\nAll outputs saved successfully!")
