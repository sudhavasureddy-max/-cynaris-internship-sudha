import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

from pathlib import Path

base_dir = Path(__file__).resolve().parent
output_dir = base_dir / "output"
output_dir.mkdir(exist_ok=True)

data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("logistic_regression", LogisticRegression(max_iter=5000))
])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
matrix = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=data.target_names)

print("Logistic Regression Classification")
print("----------------------------------")
print(f"Dataset samples: {X.shape[0]}")
print(f"Number of features: {X.shape[1]}")
print(f"Training samples: {X_train.shape[0]}")
print(f"Testing samples: {X_test.shape[0]}")
print(f"Accuracy: {accuracy:.4f}")
print("\nConfusion Matrix:")
print(matrix)
print("\nClassification Report:")
print(report)

with open(output_dir / "classification_report.txt", "w") as file:
    file.write(report)

display = ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=data.target_names
)

display.plot(cmap="Blues")
plt.title("Logistic Regression - Confusion Matrix")
plt.tight_layout()
plt.savefig(output_dir / "confusion_matrix.png")
plt.close()

print("Confusion matrix plot saved successfully.")
print("Classification report saved successfully.")