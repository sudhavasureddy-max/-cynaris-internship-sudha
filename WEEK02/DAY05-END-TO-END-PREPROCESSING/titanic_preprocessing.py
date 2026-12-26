
"""
W2D5: Titanic End-to-End Preprocessing Pipeline
"""

import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


def run_preprocessing():

    output_folder = "WEEK02/DAY05-END-TO-END-PREPROCESSING"
    eda_folder = os.path.join(output_folder, "outputs", "eda")

    os.makedirs(eda_folder, exist_ok=True)

    dataset_path = os.path.join(output_folder, "titanic.csv")
    df = pd.read_csv(dataset_path)

    print("=" * 50)
    print("TITANIC DATASET - EXPLORATORY DATA ANALYSIS")
    print("=" * 50)

    print("\nDataset Shape:", df.shape)

    print("\nFirst Five Rows:")
    print(df.head())

    print("\nDataset Information:")
    df.info()

    print("\nBasic Statistics:")
    print(df.describe(include="all"))

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDuplicate Rows:", df.duplicated().sum())

    print("\nCreating EDA plots...")

    plt.figure(figsize=(10, 6))
    sns.heatmap(df.isnull(), cbar=False, yticklabels=False)
    plt.title("Missing Values Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(eda_folder, "missing_values.png"))
    plt.close()

    plt.figure(figsize=(7, 5))
    sns.histplot(data=df, x="Age", kde=True)
    plt.title("Passenger Age Distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(eda_folder, "age_distribution.png"))
    plt.close()

    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x="Survived")
    plt.title("Passenger Survival Distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(eda_folder, "survival_distribution.png"))
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.heatmap(
        df[["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]].corr(),
        annot=True,
        cmap="coolwarm"
    )
    plt.title("Correlation Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(eda_folder, "correlation_matrix.png"))
    plt.close()

    df.describe().to_csv(
        os.path.join(eda_folder, "basic_statistics.csv")
    )

    print("EDA plots saved successfully.")

    y = df["Survived"]

    X = df.drop(
        columns=["Survived", "PassengerId", "Name", "Ticket", "Cabin"]
    )

    numerical_columns = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
    sex_column = ["Sex"]
    embarked_column = ["Embarked"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\nTRAIN-TEST SPLIT")
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    try:
        sex_encoder = OneHotEncoder(
            handle_unknown="ignore",
            drop="if_binary",
            sparse_output=False
        )
    except TypeError:
        sex_encoder = OneHotEncoder(
            handle_unknown="ignore",
            drop="if_binary",
            sparse=False
        )

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    sex_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", sex_encoder)
    ])

    embarked_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, numerical_columns),
            ("sex", sex_pipeline, sex_column),
            ("embarked", embarked_pipeline, embarked_column)
        ],
        sparse_threshold=0
    )

    pipeline = Pipeline([
        ("preprocess", preprocessor)
    ])

    print("\nFitting preprocessing pipeline on training data...")

    pipeline.fit(X_train, y_train)

    model_path = os.path.join(
        output_folder,
        "titanic_preprocessor.pkl"
    )

    joblib.dump(pipeline, model_path)

    print("Fitted preprocessing pipeline saved successfully.")

    processed_array = pipeline.transform(X)

    feature_names = pipeline.named_steps[
        "preprocess"
    ].get_feature_names_out()

    processed_df = pd.DataFrame(
        processed_array,
        columns=feature_names
    )

    processed_df["Survived"] = y.reset_index(drop=True)

    processed_df = processed_df.replace(
        [np.inf, -np.inf], np.nan
    )

    assert processed_df.shape == (891, 10), "Unexpected dataset shape"

    assert processed_df.isnull().sum().sum() == 0, (
        "Missing values found"
    )

    assert not processed_df.columns.duplicated().any(), (
        "Duplicate columns found"
    )

    output_path = os.path.join(
        output_folder,
        "titanic_processed.csv"
    )

    processed_df.to_csv(output_path, index=False)

    print("\n" + "=" * 50)
    print("PREPROCESSING RESULTS")
    print("=" * 50)

    print("Final Dataset Shape:", processed_df.shape)
    print("Remaining Missing Values:", processed_df.isnull().sum().sum())
    print("Duplicate Rows:", processed_df.duplicated().sum())

    print("\nProcessed Dataset Preview:")
    print(processed_df.head())

    print("\nProcessed dataset saved to:", output_path)
    print("Fitted pipeline saved to:", model_path)
    print("EDA files saved to:", eda_folder)

    print("\nAll verification checks passed!")
    print("Program executed successfully!")


if __name__ == "__main__":
    run_preprocessing()
