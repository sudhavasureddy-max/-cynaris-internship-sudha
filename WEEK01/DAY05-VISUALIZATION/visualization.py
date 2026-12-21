
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "india_data.csv"
OUTPUT_DIR = BASE_DIR / "output"


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    df["Population"] = pd.to_numeric(
        df["Population"].astype(str).str.replace(",", ""),
        errors="coerce"
    )

    df["Growth"] = pd.to_numeric(
        df["Growth"].astype(str).str.replace("%", ""),
        errors="coerce"
    )

    return df


def create_histograms(df):
    numeric_columns = df.select_dtypes(include="number").columns

    for column in numeric_columns:
        plt.figure(figsize=(8, 5))
        sns.histplot(data=df, x=column, kde=True)
        plt.title(f"Distribution of {column}")
        plt.xlabel(column)
        plt.ylabel("Frequency")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"{column}_histogram.png")
        plt.close()


def create_boxplots(df):
    numeric_columns = df.select_dtypes(include="number").columns

    for column in numeric_columns:
        plt.figure(figsize=(8, 5))
        sns.boxplot(data=df, x=column)
        plt.title(f"Outlier Analysis of {column}")
        plt.xlabel(column)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"{column}_boxplot.png")
        plt.close()


def create_correlation_heatmap(df):
    correlation = df.select_dtypes(include="number").corr()

    plt.figure(figsize=(10, 7))
    sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png")
    plt.close()


def create_state_bar_chart(df):
    top_states = df["State"].value_counts().head(10)

    plt.figure(figsize=(12, 6))
    sns.barplot(x=top_states.values, y=top_states.index)
    plt.title("Top 10 States by District Records")
    plt.xlabel("Number of District Records")
    plt.ylabel("State")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "top_10_states.png")
    plt.close()


def create_scatter_plot(df):
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df, x="Population", y="Literacy")
    plt.title("Population vs Literacy")
    plt.xlabel("Population")
    plt.ylabel("Literacy Rate")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "population_vs_literacy.png")
    plt.close()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()

    print("Dataset Shape:", df.shape)
    print("\nData Types:\n", df.dtypes)
    print("\nMissing Values:\n", df.isnull().sum())

    create_histograms(df)
    create_boxplots(df)
    create_correlation_heatmap(df)
    create_state_bar_chart(df)
    create_scatter_plot(df)

    print("\nAll visualizations created successfully.")
    print("Output folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
