
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    RocCurveDisplay
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")

print("Dataset loaded successfully")
print("Dataset shape:", X.shape)
print("Target classes:", data.target_names)
print("Missing values:", X.isnull().sum().sum())

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nData splitting completed")
print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

svm_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", SVC(probability=True, random_state=42))
])

svm_parameters = {
    "model__C": [0.1, 1, 10, 100],
    "model__kernel": ["linear", "rbf"],
    "model__gamma": ["scale", "auto"]
}

svm_grid = GridSearchCV(
    svm_pipeline,
    svm_parameters,
    cv=cv,
    scoring="accuracy",
    n_jobs=-1
)

svm_grid.fit(X_train, y_train)

best_svm = svm_grid.best_estimator_

print("\nSVM training completed")
print("Best SVM parameters:", svm_grid.best_params_)
print("SVM CV accuracy:", svm_grid.best_score_)

knn_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", KNeighborsClassifier())
])

knn_parameters = {
    "model__n_neighbors": [3, 5, 7, 9, 11],
    "model__weights": ["uniform", "distance"],
    "model__metric": ["euclidean", "manhattan"]
}

knn_grid = GridSearchCV(
    knn_pipeline,
    knn_parameters,
    cv=cv,
    scoring="accuracy",
    n_jobs=-1
)

knn_grid.fit(X_train, y_train)

best_knn = knn_grid.best_estimator_

print("\nKNN training completed")
print("Best KNN parameters:", knn_grid.best_params_)
print("KNN CV accuracy:", knn_grid.best_score_)

models = {
    "SVM": best_svm,
    "KNN": best_knn
}

results = []

for model_name, model in models.items():
    y_pred = model.predict(X_test)
    y_probability = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    balanced_accuracy = balanced_accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_probability)

    results.append({
        "Model": model_name,
        "CV Accuracy": (
            svm_grid.best_score_
            if model_name == "SVM"
            else knn_grid.best_score_
        ),
        "Test Accuracy": accuracy,
        "Balanced Accuracy": balanced_accuracy,
        "ROC AUC": roc_auc
    })

    print(f"\n{'=' * 40}")
    print(model_name, "Evaluation")
    print(f"{'=' * 40}")
    print("Test Accuracy:", round(accuracy, 4))
    print("Balanced Accuracy:", round(balanced_accuracy, 4))
    print("ROC AUC:", round(roc_auc, 4))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=data.target_names))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest")
    plt.title(f"{model_name} Confusion Matrix")
    plt.colorbar()
    plt.xticks([0, 1], data.target_names, rotation=20)
    plt.yticks([0, 1], data.target_names)
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")

    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_DIR, f"{model_name.lower()}_confusion_matrix.png")
    )
    plt.close()

results_df = pd.DataFrame(results)

print("\nModel Comparison")
print(results_df.to_string(index=False))

results_df.to_csv(
    os.path.join(OUTPUT_DIR, "model_comparison.csv"),
    index=False
)

plt.figure(figsize=(8, 6))

for model_name, model in models.items():
    RocCurveDisplay.from_estimator(
        model,
        X_test,
        y_test,
        name=model_name,
        ax=plt.gca()
    )

plt.title("SVM vs KNN ROC Curve")
plt.savefig(os.path.join(OUTPUT_DIR, "roc_comparison.png"))
plt.close()

for model_name, model in models.items():
    model_path = os.path.join(
        MODEL_DIR,
        f"{model_name.lower()}_model.joblib"
    )
    joblib.dump(model, model_path)

print("\nModels saved successfully")

metrics_path = os.path.join(OUTPUT_DIR, "metrics.txt")

with open(metrics_path, "w", encoding="utf-8") as file:
    file.write("SVM AND KNN MODEL EVALUATION\n")
    file.write("============================\n\n")
    file.write(results_df.to_string(index=False))
    file.write("\n\nBest SVM Parameters:\n")
    file.write(str(svm_grid.best_params_))
    file.write("\n\nBest KNN Parameters:\n")
    file.write(str(knn_grid.best_params_))

print("Metrics saved successfully")
print("Output files saved in:", OUTPUT_DIR)
print("Model files saved in:", MODEL_DIR)
print("\nW3D4 SVM and KNN project completed successfully")
