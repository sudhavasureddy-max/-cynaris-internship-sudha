
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

os.makedirs("output", exist_ok=True)

df = pd.read_csv("data/india_data.csv")

df["Population"] = df["Population"].str.replace(",", "", regex=False).astype(float)
df["Growth"] = df["Growth"].str.replace("%", "", regex=False).str.strip().astype(float)

print("DATASET LOADED SUCCESSFULLY")
print("Dataset Shape:", df.shape)

print("\nDATASET INFORMATION")
df.info()

print("\nDESCRIPTIVE STATISTICS")
print(df.describe())

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nDUPLICATE ROWS")
print(df.duplicated().sum())

print("\nFIRST 10 ROWS")
print(df.head(10))

numeric_columns = df.select_dtypes(include=np.number).columns.tolist()
categorical_columns = df.select_dtypes(exclude=np.number).columns.tolist()

print("\nNUMERIC COLUMNS")
print(numeric_columns)

print("\nCATEGORICAL COLUMNS")
print(categorical_columns)

print("\nFIVE DATASET OBSERVATIONS")
print("1. The dataset contains", df.shape[0], "rows and", df.shape[1], "columns.")
print("2. The dataset contains", len(numeric_columns), "numeric columns.")
print("3. The dataset contains", len(categorical_columns), "categorical columns.")
print("4. Total missing values:", df.isnull().sum().sum())
print("5. Total duplicate rows:", df.duplicated().sum())

for column in numeric_columns:
    plt.figure(figsize=(8, 5))
    plt.hist(df[column].dropna(), bins=20, edgecolor="black")
    plt.title(f"Distribution of {column}")
    plt.xlabel(column)
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(f"output/{column}_distribution.png")
    plt.close()

print("\nNUMERIC DISTRIBUTION GRAPHS SAVED")

correlation_matrix = df[numeric_columns].corr()

plt.figure(figsize=(10, 7))
image = plt.imshow(correlation_matrix, cmap="coolwarm", aspect="auto")
plt.colorbar(image)

plt.xticks(
    range(len(numeric_columns)),
    numeric_columns,
    rotation=45,
    ha="right"
)

plt.yticks(range(len(numeric_columns)), numeric_columns)

for i in range(len(numeric_columns)):
    for j in range(len(numeric_columns)):
        plt.text(
            j,
            i,
            f"{correlation_matrix.iloc[i, j]:.2f}",
            ha="center",
            va="center"
        )

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("output/correlation_heatmap.png")
plt.close()

print("\nCORRELATION MATRIX")
print(correlation_matrix)

print("\nCORRELATION HEATMAP SAVED")

top_states = df["State"].value_counts().head(10)

print("\nTOP 10 STATES BY DISTRICT COUNT")
print(top_states)

plt.figure(figsize=(10, 6))
top_states.plot(kind="bar", edgecolor="black")
plt.title("Top 10 States by District Count")
plt.xlabel("State")
plt.ylabel("Number of District Records")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("output/top_10_states.png")
plt.close()

print("\nTOP 10 STATES GRAPH SAVED")

print("\nEDA ANALYSIS COMPLETED SUCCESSFULLY")
print("Check the output folder for saved graphs.")
