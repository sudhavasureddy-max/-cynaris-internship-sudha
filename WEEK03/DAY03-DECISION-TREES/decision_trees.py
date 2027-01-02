
from pathlib import Path
import logging

import joblib
import matplotlib.pyplot as plt
import numpy as np

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    RocCurveDisplay,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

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


def evaluate_model(name, model, X_train, X_test, y_train, y_test, data):
    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)
    test_probabilities = model.predict_proba(X_test)[:, 1]

    train_accuracy = accuracy_score(y_train, train_predictions)
    test_accuracy = accuracy_score(y_test, test_predictions)
    balanced_accuracy = balanced_accuracy_score(y_test, test_predictions)
    roc_auc = roc_auc_score(y_test, test_probabilities)

    matrix = confusion_matrix(y_test, test_predictions)

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=data.target_names,
    )
    display.plot(cmap="Blues")
    plt.title(f"{name} Confusion Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{name.lower().replace(' ', '_')}_confusion_matrix.png")
    plt.close()

    RocCurveDisplay.from_predictions(y_test, test_probabilities)
    plt.title(f"{name} ROC Curve")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{name.lower().replace(' ', '_')}_roc_curve.png")
    plt.close()

    classification = classification_report(
        y_test,
        test_predictions,
        target_names=data.target_names,
    )

    gap = train_accuracy - test_accuracy

    if gap > 0.05:
        logging.warning("%s may be overfitting. Train-test gap: %.4f", name, gap)
    else:
        logging.info("%s overfitting gap: %.4f", name, gap)

    return {
        "name": name,
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "balanced_accuracy": balanced_accuracy,
        "roc_auc": roc_auc,
        "gap": gap,
        "confusion_matrix": matrix,
        "classification_report": classification,
    }


def main():
    np.random.seed(RANDOM_SEED)

    data = load_breast_cancer()
    X = data.data
    y = data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_SEED,
        stratify=y,
    )

    cv_strategy = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_SEED,
    )

    tree_grid = GridSearchCV(
        DecisionTreeClassifier(random_state=RANDOM_SEED),
        {
            "criterion": ["gini", "entropy"],
            "max_depth": [3, 4, 5, 7],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "class_weight": [None, "balanced"],
        },
        scoring="accuracy",
        cv=cv_strategy,
        n_jobs=-1,
    )

    forest_grid = GridSearchCV(
        RandomForestClassifier(random_state=RANDOM_SEED),
        {
            "n_estimators": [100, 200],
            "max_depth": [5, 10, None],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [1, 2],
            "max_features": ["sqrt", "log2"],
            "class_weight": [None, "balanced"],
        },
        scoring="accuracy",
        cv=cv_strategy,
        n_jobs=-1,
    )

    logging.info("Training Decision Tree...")
    tree_grid.fit(X_train, y_train)
    best_tree = tree_grid.best_estimator_

    logging.info("Training Random Forest...")
    forest_grid.fit(X_train, y_train)
    best_forest = forest_grid.best_estimator_

    tree_results = evaluate_model(
        "Decision Tree",
        best_tree,
        X_train,
        X_test,
        y_train,
        y_test,
        data,
    )

    forest_results = evaluate_model(
        "Random Forest",
        best_forest,
        X_train,
        X_test,
        y_train,
        y_test,
        data,
    )

    plt.figure(figsize=(22, 12))
    plot_tree(
        best_tree,
        feature_names=data.feature_names,
        class_names=data.target_names,
        filled=True,
        rounded=True,
        max_depth=4,
        fontsize=7,
    )
    plt.title("Tuned Decision Tree")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "decision_tree_visualization.png")
    plt.close()

    importance = best_forest.feature_importances_
    indices = np.argsort(importance)[-10:]

    plt.figure(figsize=(10, 6))
    plt.barh(data.feature_names[indices], importance[indices])
    plt.xlabel("Feature Importance")
    plt.title("Top 10 Random Forest Features")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_importance.png")
    plt.close()

    joblib.dump(best_tree, MODEL_DIR / "decision_tree_model.joblib")
    joblib.dump(best_forest, MODEL_DIR / "random_forest_model.joblib")

    report_lines = [
        "DECISION TREES AND RANDOM FORESTS",
        "=================================",
        f"Dataset samples: {len(X)}",
        f"Features: {X.shape[1]}",
        f"Training samples: {len(X_train)}",
        f"Testing samples: {len(X_test)}",
        "",
        f"Decision Tree CV accuracy: {tree_grid.best_score_:.4f}",
        f"Decision Tree parameters: {tree_grid.best_params_}",
        f"Random Forest CV accuracy: {forest_grid.best_score_:.4f}",
        f"Random Forest parameters: {forest_grid.best_params_}",
    ]

    for result in [tree_results, forest_results]:
        report_lines.extend([
            "",
            result["name"],
            f"Training accuracy: {result['train_accuracy']:.4f}",
            f"Test accuracy: {result['test_accuracy']:.4f}",
            f"Balanced accuracy: {result['balanced_accuracy']:.4f}",
            f"ROC-AUC: {result['roc_auc']:.4f}",
            f"Train-test gap: {result['gap']:.4f}",
            "Confusion matrix:",
            str(result["confusion_matrix"]),
            "Classification report:",
            result["classification_report"],
        ])

    report = "\n".join(report_lines)
    (OUTPUT_DIR / "metrics.txt").write_text(report, encoding="utf-8")

    print("\n" + report)
    print("\nAll plots, metrics and model files saved successfully.")


if __name__ == "__main__":
    main()
