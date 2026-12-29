
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    roc_auc_score,
    RocCurveDisplay
)

base_dir = Path(__file__).resolve().parent
output_dir = base_dir / "output"
model_dir = base_dir / "models"

output_dir.mkdir(exist_ok=True)
model_dir.mkdir(exist_ok=True)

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

cv_scores = cross_val_score(
    model,
    X_train,
    y_train,
    cv=5,
    scoring="accuracy"
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
matrix = confusion_matrix(y_test, y_pred)
report = classification_report(
    y_test,
    y_pred,
    target_names=data.target_names
)
roc_auc = roc_auc_score(y_test, y_proba)

print("Logistic Regression Classification")
print("----------------------------------")
print(f"Dataset samples: {X.shape[0]}")
print(f"Number of features: {X.shape[1]}")
print(f"Training samples: {X_train.shape[0]}")
print(f"Testing samples: {X_test.shape[0]}")
print(f"Accuracy: {accuracy:.4f}")
print(f"5-Fold Cross-Validation Accuracy: {cv_scores.mean():.4f}")
print(f"Cross-Validation Standard Deviation: {cv_scores.std():.4f}")
print(f"ROC-AUC Score: {roc_auc:.4f}")

print("\nConfusion Matrix:")
print(matrix)

print("\nClassification Report:")
print(report)

with open(output_dir / "classification_report.txt", "w") as file:
    file.write(report)

with open(output_dir / "metrics.txt", "w") as file:
    file.write(f"Accuracy: {accuracy:.4f}\n")
    file.write(f"5-Fold CV Accuracy: {cv_scores.mean():.4f}\n")
    file.write(f"CV Standard Deviation: {cv_scores.std():.4f}\n")
    file.write(f"ROC-AUC Score: {roc_auc:.4f}\n")

display = ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=data.target_names
)

display.plot(cmap="Blues")
plt.title("Logistic Regression - Confusion Matrix")
plt.tight_layout()
plt.savefig(output_dir / "confusion_matrix.png")
plt.close()

RocCurveDisplay.from_predictions(y_test, y_proba)
plt.title("Logistic Regression - ROC Curve")
plt.tight_layout()
plt.savefig(output_dir / "roc_curve.png")
plt.close()

model_path = model_dir / "logistic_regression_model.joblib"
joblib.dump(model, model_path)

print("\nConfusion matrix plot saved successfully.")
print("ROC curve saved successfully.")
print("Classification report saved successfully.")
print(f"Metrics saved to: {output_dir / 'metrics.txt'}")
print(f"Model saved to: {model_path}")
