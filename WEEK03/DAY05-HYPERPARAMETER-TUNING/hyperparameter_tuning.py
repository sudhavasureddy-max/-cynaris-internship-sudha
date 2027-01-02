
from pathlib import Path
import logging

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
MODEL_DIR = BASE_DIR / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)


def evaluate_model(name, model, X_test, y_test, target_names):
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    roc_auc = roc_auc_score(y_test, probabilities)
    matrix = confusion_matrix(y_test, predictions)

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=target_names,
    )
    display.plot(cmap="Blues")
    plt.title(f"{name} Confusion Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{name.lower()}_confusion_matrix.png")
    plt.close()

    report = classification_report(
        y_test,
        predictions,
        target_names=target_names,
    )

    return {
        "model": name,
        "accuracy": accuracy,
        "roc_auc": roc_auc,
        "confusion_matrix": matrix,
        "classification_report": report,
    }


def main():
    np.random.seed(RANDOM_SEED)

    logging.info("Loading Breast Cancer Wisconsin dataset")

    dataset = load_breast_cancer()
    X = dataset.data
    y = dataset.target

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_SEED,
        stratify=y,
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_SEED,
    )

    svm_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(probability=True, random_state=RANDOM_SEED)),
    ])

    knn_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", KNeighborsClassifier()),
    ])

    svm_grid = {
        "classifier__C": [0.1, 1, 10, 100],
        "classifier__kernel": ["linear", "rbf"],
        "classifier__gamma": ["scale", "auto"],
    }

    knn_grid = {
        "classifier__n_neighbors": [3, 5, 7, 9, 11, 13],
        "classifier__weights": ["uniform", "distance"],
        "classifier__metric": ["euclidean", "manhattan"],
    }

    logging.info("Running SVM GridSearchCV")

    svm_search = GridSearchCV(
        svm_pipeline,
        svm_grid,
        scoring="accuracy",
        cv=cv,
        n_jobs=-1,
    )
    svm_search.fit(X_train, y_train)

    logging.info("Running KNN RandomizedSearchCV")

    knn_search = RandomizedSearchCV(
        knn_pipeline,
        knn_grid,
        n_iter=12,
        scoring="accuracy",
        cv=cv,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    knn_search.fit(X_train, y_train)

    models = {
        "SVM": svm_search.best_estimator_,
        "KNN": knn_search.best_estimator_,
    }

    results = []

    for name, model in models.items():
        result = evaluate_model(
            name,
            model,
            X_test,
            y_test,
            dataset.target_names,
        )
        results.append(result)

        joblib.dump(model, MODEL_DIR / f"{name.lower()}_best_model.joblib")

    results_df = pd.DataFrame([
        {
            "Model": result["model"],
            "Test Accuracy": result["accuracy"],
            "ROC-AUC": result["roc_auc"],
        }
        for result in results
    ])

    results_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    report_lines = [
        "HYPERPARAMETER TUNING RESULTS",
        "============================",
        f"Dataset samples: {len(X)}",
        f"Features: {X.shape[1]}",
        f"Training samples: {len(X_train)}",
        f"Testing samples: {len(X_test)}",
        "",
        f"SVM best CV accuracy: {svm_search.best_score_:.4f}",
        f"SVM best parameters: {svm_search.best_params_}",
        "",
        f"KNN best CV accuracy: {knn_search.best_score_:.4f}",
        f"KNN best parameters: {knn_search.best_params_}",
    ]

    for result in results:
        report_lines.extend([
            "",
            result["model"],
            f"Test accuracy: {result['accuracy']:.4f}",
            f"ROC-AUC: {result['roc_auc']:.4f}",
            "Confusion matrix:",
            str(result["confusion_matrix"]),
            "Classification report:",
            result["classification_report"],
        ])

    report = "\n".join(report_lines)

    (OUTPUT_DIR / "metrics.txt").write_text(
        report,
        encoding="utf-8",
    )

    print("\n" + report)
    print("\nAll models, metrics and comparison files saved successfully.")


if __name__ == "__main__":
    main()
