# Week 01 - Day 04: Exploratory Data Analysis (EDA)

## Project Overview

This project performs Exploratory Data Analysis (EDA) on an Indian district dataset using Python, Pandas, NumPy, and Matplotlib.

The objective is to understand the dataset, examine statistical information, identify missing values and duplicates, visualize numerical distributions, analyze correlations, and identify the top 10 states by district count.

## Dataset Information

- Dataset: India District Dataset
- Total Records: 610
- Total Columns: 7
- Numeric Columns: 5
- Categorical Columns: 2

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib

## Tasks Completed

### 1. Data Loading and Inspection

- Loaded the CSV dataset using Pandas.
- Checked dataset shape.
- Examined column information using `df.info()`.
- Generated descriptive statistics using `df.describe()`.

### 2. Data Quality Analysis

- Checked missing values using `df.isnull().sum()`.
- Checked duplicate records using `df.duplicated().sum()`.
- Converted Population and Growth columns into numeric data types.

### 3. Data Visualization

- Created distribution histograms for all five numerical columns.
- Generated a correlation heatmap.
- Created a bar chart showing the top 10 states by district count.

### 4. Key Findings

- Dataset contains 610 records and 7 columns.
- No missing values were found.
- No duplicate records were found.
- Population and Ranking have a strong negative correlation of approximately -0.89.
- Uttar Pradesh has the highest number of district records.

## Output Files

The output folder contains:

- Ranking_distribution.png
- Population_distribution.png
- Growth_distribution.png
- Sex-Ratio_distribution.png
- Literacy_distribution.png
- correlation_heatmap.png
- top_10_states.png

## How to Run

1. Activate the virtual environment.
2. Install the required libraries.
3. Run the following command:

```bash
python eda_analysis.py
```

## Conclusion

Exploratory Data Analysis helped understand the structure, quality, and patterns of the Indian district dataset. The visualizations and statistical analysis provide useful insights for further data analysis and machine learning tasks.