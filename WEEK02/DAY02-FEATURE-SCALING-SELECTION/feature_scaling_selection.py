
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    Normalizer,
    OneHotEncoder
)
from sklearn.feature_selection import SelectKBest, f_classif, chi2, RFE
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


# ==========================================
# 1. LOAD DATASET
# ==========================================

DATA_PATH = Path("data/student_performance.csv")
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("\nDATASET LOADED SUCCESSFULLY")
print(df.head())
print("\nDataset shape:", df.shape)
print("\nMissing values:")
print(df.isnull().sum())


# ==========================================
# 2. CREATE CLASSIFICATION TARGET
# ==========================================

df["Performance_Level"] = pd.cut(
    df["Final_Score"],
    bins=[-np.inf, 60, 80, np.inf],
    labels=["Low", "Medium", "High"],
    right=False
)

print("\nPERFORMANCE LEVEL COUNTS")
print(df["Performance_Level"].value_counts())


# ==========================================
# 3. PREPARE FEATURES
# ==========================================

numerical_columns = [
    "Study_Hours",
    "Attendance",
    "Previous_Score"
]

categorical_columns = [
    "Gender",
    "Study_Method",
    "Parental_Education"
]

X_numeric = df[numerical_columns].copy()

X = df[numerical_columns + categorical_columns].copy()
y = df["Performance_Level"].astype(str)

# Split before fitting preprocessing or feature selection.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)


# ==========================================
# 4. APPLY FOUR SCALING METHODS
# ==========================================

scalers = {
    "StandardScaler": StandardScaler(),
    "MinMaxScaler": MinMaxScaler(),
    "RobustScaler": RobustScaler(),
    "Normalizer": Normalizer()
}

scaling_results = {}

for name, scaler in scalers.items():

    scaled_values = scaler.fit_transform(X_numeric)

    scaled_df = pd.DataFrame(
        scaled_values,
        columns=numerical_columns
    )

    scaling_results[name] = scaled_df

    scaled_df.to_csv(
        OUTPUT_DIR / f"{name.lower()}_results.csv",
        index=False
    )

    print(f"\n{name} RESULTS")
    print(scaled_df.round(3))


# ==========================================
# 5. BEFORE AND AFTER DISTRIBUTION PLOTS
# ==========================================

fig, axes = plt.subplots(5, 3, figsize=(16, 20))

for column_index, column in enumerate(numerical_columns):

    sns.histplot(
        X_numeric[column],
        kde=True,
        ax=axes[0, column_index]
    )

    axes[0, column_index].set_title(
        f"{column} - Before Scaling"
    )

    for row_index, scaler_name in enumerate(
        scaling_results,
        start=1
    ):

        sns.histplot(
            scaling_results[scaler_name][column],
            kde=True,
            ax=axes[row_index, column_index]
        )

        axes[row_index, column_index].set_title(
            f"{column} - {scaler_name}"
        )

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "scaling_distributions.png",
    dpi=300
)

plt.close()

print("\nScaling distribution plot saved successfully!")


# ==========================================
# 6. ENCODE CATEGORICAL FEATURES
# ==========================================

encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

X_train_encoded_cat = encoder.fit_transform(
    X_train[categorical_columns]
)

X_test_encoded_cat = encoder.transform(
    X_test[categorical_columns]
)

feature_names = (
    numerical_columns
    + list(
        encoder.get_feature_names_out(categorical_columns)
    )
)

X_train_encoded = np.column_stack([
    X_train[numerical_columns].values,
    X_train_encoded_cat
])

X_test_encoded = np.column_stack([
    X_test[numerical_columns].values,
    X_test_encoded_cat
])

print("\nENCODED FEATURE NAMES")
print(feature_names)


# ==========================================
# 7. SELECTKBEST - F_CLASSIF
# ==========================================

k = min(5, X_train_encoded.shape[1])

f_selector = SelectKBest(
    score_func=f_classif,
    k=k
)

f_selector.fit(X_train_encoded, y_train)

f_results = pd.DataFrame({
    "Feature": feature_names,
    "Score": f_selector.scores_,
    "Selected": f_selector.get_support()
})

f_results = f_results.sort_values(
    by="Score",
    ascending=False
)

print("\nF_CLASSIF FEATURE RESULTS")
print(f_results)

f_results.to_csv(
    OUTPUT_DIR / "f_classif_results.csv",
    index=False
)


# ==========================================
# 8. SELECTKBEST - CHI2
# ==========================================

chi_scaler = MinMaxScaler()

X_train_chi = chi_scaler.fit_transform(
    X_train_encoded
)

chi_selector = SelectKBest(
    score_func=chi2,
    k=k
)

chi_selector.fit(X_train_chi, y_train)

chi_results = pd.DataFrame({
    "Feature": feature_names,
    "Score": chi_selector.scores_,
    "Selected": chi_selector.get_support()
})

chi_results = chi_results.sort_values(
    by="Score",
    ascending=False
)

print("\nCHI2 FEATURE RESULTS")
print(chi_results)

chi_results.to_csv(
    OUTPUT_DIR / "chi2_results.csv",
    index=False
)


# ==========================================
# 9. COMPARE FEATURE RANKINGS
# ==========================================

comparison = f_results[
    ["Feature", "Score", "Selected"]
].merge(
    chi_results[
        ["Feature", "Score", "Selected"]
    ],
    on="Feature",
    suffixes=("_f_classif", "_chi2")
)

comparison.to_csv(
    OUTPUT_DIR / "feature_ranking_comparison.csv",
    index=False
)

print("\nFEATURE RANKING COMPARISON")
print(comparison)


# ==========================================
# 10. RFE - LOGISTIC REGRESSION
# ==========================================

rfe_scaler = StandardScaler()

X_train_rfe = X_train_encoded.copy()

X_train_rfe[:, :len(numerical_columns)] = (
    rfe_scaler.fit_transform(
        X_train_encoded[:, :len(numerical_columns)]
    )
)

logistic_model = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    random_state=42
)

rfe = RFE(
    estimator=logistic_model,
    n_features_to_select=5,
    step=1
)

rfe.fit(X_train_rfe, y_train)

rfe_results = pd.DataFrame({
    "Feature": feature_names,
    "Ranking": rfe.ranking_,
    "Selected": rfe.support_
})

rfe_results = rfe_results.sort_values(
    by="Ranking"
)

print("\nRFE RESULTS")
print(rfe_results)

rfe_results.to_csv(
    OUTPUT_DIR / "rfe_results.csv",
    index=False
)

print("\nSELECTED FEATURES")
print(rfe_results[rfe_results["Selected"]])

print("\nELIMINATED FEATURES")
print(rfe_results[~rfe_results["Selected"]])


# ==========================================
# 11. FEATURE VISUALIZATIONS
# ==========================================

plt.figure(figsize=(12, 6))

sns.barplot(
    data=f_results,
    x="Score",
    y="Feature"
)

plt.title("Feature Scores - F Classification")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "f_classif_features.png",
    dpi=300
)

plt.close()


plt.figure(figsize=(12, 6))

sns.barplot(
    data=chi_results,
    x="Score",
    y="Feature"
)

plt.title("Feature Scores - Chi-Square")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "chi2_features.png",
    dpi=300
)

plt.close()


print("\n====================================")
print("W2D2 FEATURE SCALING AND SELECTION COMPLETED!")
print("====================================")
