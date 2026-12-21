

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.preprocessing import (
    LabelEncoder,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
    MinMaxScaler,
    RobustScaler
)
from sklearn.feature_selection import SelectKBest, f_regression

data_path = Path("data") / "student_performance.csv"
output_dir = Path("output")
output_dir.mkdir(exist_ok=True)

df = pd.read_csv(data_path)

print("DATASET LOADED SUCCESSFULLY")
print("\nFirst five rows:")
print(df.head())

print("\nDataset shape:", df.shape)
print("\nColumn names:", df.columns.tolist())
print("\nData types:")
print(df.dtypes)
print("\nMissing values:")
print(df.isnull().sum())

# LABEL ENCODING

label_encoder = LabelEncoder()
label_encoded = df.copy()

label_encoded["Gender_Encoded"] = label_encoder.fit_transform(
    label_encoded["Gender"]
)

print("\nLABEL ENCODING")
print(label_encoded[["Gender", "Gender_Encoded"]])

# ONE HOT ENCODING

onehot_encoder = OneHotEncoder(sparse_output=False)

onehot_encoded = onehot_encoder.fit_transform(
    df[["Study_Method"]]
)

onehot_df = pd.DataFrame(
    onehot_encoded,
    columns=onehot_encoder.get_feature_names_out(["Study_Method"])
)

print("\nONE HOT ENCODING")
print(onehot_df)

# ORDINAL ENCODING

ordinal_encoder = OrdinalEncoder(
    categories=[["School", "Graduate", "Postgraduate"]]
)

ordinal_encoded = df.copy()

ordinal_encoded["Education_Encoded"] = ordinal_encoder.fit_transform(
    ordinal_encoded[["Parental_Education"]]
)

print("\nORDINAL ENCODING")
print(ordinal_encoded[["Parental_Education", "Education_Encoded"]])

# FEATURE SCALING

numerical_columns = [
    "Study_Hours",
    "Attendance",
    "Previous_Score"
]

X = df[numerical_columns]

standard_scaler = StandardScaler()
standard_scaled = standard_scaler.fit_transform(X)

minmax_scaler = MinMaxScaler()
minmax_scaled = minmax_scaler.fit_transform(X)

robust_scaler = RobustScaler()
robust_scaled = robust_scaler.fit_transform(X)

standard_df = pd.DataFrame(standard_scaled, columns=numerical_columns)
minmax_df = pd.DataFrame(minmax_scaled, columns=numerical_columns)
robust_df = pd.DataFrame(robust_scaled, columns=numerical_columns)

print("\nSTANDARD SCALER")
print(standard_df)

print("\nMINMAX SCALER")
print(minmax_df)

print("\nROBUST SCALER")
print(robust_df)

# SCALING VISUALIZATION

fig, axes = plt.subplots(1, 4, figsize=(18, 5))

sns.boxplot(data=X, ax=axes[0])
axes[0].set_title("Before Scaling")

sns.boxplot(data=standard_df, ax=axes[1])
axes[1].set_title("Standard Scaler")

sns.boxplot(data=minmax_df, ax=axes[2])
axes[2].set_title("MinMax Scaler")

sns.boxplot(data=robust_df, ax=axes[3])
axes[3].set_title("Robust Scaler")

plt.tight_layout()
plt.savefig(output_dir / "scaling_comparison.png")
plt.close()

print("\nScaling visualization saved successfully!")

# FEATURE SELECTION

encoded_df = df.copy()

encoded_df["Gender"] = label_encoder.fit_transform(encoded_df["Gender"])

encoded_df = pd.get_dummies(
    encoded_df,
    columns=["Study_Method"],
    dtype=int
)

encoded_df["Parental_Education"] = ordinal_encoder.fit_transform(
    encoded_df[["Parental_Education"]]
)

X_features = encoded_df.drop(columns=["Final_Score"])
y_target = encoded_df["Final_Score"]

selector = SelectKBest(score_func=f_regression, k=5)
selected_features = selector.fit_transform(X_features, y_target)

feature_scores = pd.DataFrame({
    "Feature": X_features.columns,
    "Score": selector.scores_,
    "Selected": selector.get_support()
})

feature_scores = feature_scores.sort_values(
    by="Score",
    ascending=False
)

print("\nFEATURE SELECTION RESULTS")
print(feature_scores)

top_features = feature_scores[feature_scores["Selected"]]

print("\nTOP 5 SELECTED FEATURES")
print(top_features)

feature_scores.to_csv(
    output_dir / "feature_selection_results.csv",
    index=False
)

# FEATURE SELECTION VISUALIZATION

plt.figure(figsize=(10, 6))

sns.barplot(
    data=top_features,
    x="Score",
    y="Feature"
)

plt.title("Top 5 Selected Features")
plt.xlabel("F-Regression Score")
plt.ylabel("Features")
plt.tight_layout()

plt.savefig(output_dir / "top_5_features.png")
plt.close()

print("\nFeature selection visualization saved successfully!")
print("\nW2D1 FEATURE ENGINEERING COMPLETED!")
