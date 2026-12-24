
import numpy as np
import pandas as pd

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

data = load_diabetes()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")

print("=" * 50)
print("DATASET INFORMATION")
print("=" * 50)

print("Dataset Shape:", X.shape)
print("\nFirst Five Rows:")
print(X.head())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\n" + "=" * 50)
print("TRAIN TEST SPLIT")
print("=" * 50)

print("Total Records:", len(X))
print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n" + "=" * 50)
print("MODEL EVALUATION")
print("=" * 50)

print("Mean Squared Error (MSE):", round(mse, 2))
print("Root Mean Squared Error (RMSE):", round(rmse, 2))
print("R2 Score:", round(r2, 2))

cv_scores = cross_val_score(
    LinearRegression(),
    X_train,
    y_train,
    cv=5,
    scoring="r2"
)

print("\n" + "=" * 50)
print("5-FOLD CROSS-VALIDATION")
print("=" * 50)

for fold, score in enumerate(cv_scores, start=1):
    print(f"Fold {fold} R2 Score: {score:.4f}")

average_score = cv_scores.mean()

print("\nAverage CV R2 Score:", round(average_score, 2))

print("\nProgram executed successfully!")
