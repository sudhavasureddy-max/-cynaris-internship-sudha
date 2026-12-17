# Week 01 - Day 04: Exploratory Data Analysis (EDA)

## Project Overview

This project performs Exploratory Data Analysis (EDA) on an Indian District Dataset using Python, Pandas, Matplotlib, and Seaborn.

The main objective is to understand the dataset, identify patterns, check data quality, calculate statistical summaries, and create visualizations.

## Dataset Details

- **Dataset:** Indian District Dataset
- **Total Records:** 610
- **Total Columns:** 7

### Columns

1. Ranking
2. District
3. State
4. Population
5. Growth
6. Sex-Ratio
7. Literacy

## Tasks Performed

- Loaded the dataset using Pandas.
- Checked dataset shape and column names.
- Examined data types using `info()`.
- Generated statistical summaries using `describe()`.
- Checked for missing values.
- Checked for duplicate records.
- Converted Population and Growth columns into numeric formats.
- Identified numerical and categorical columns.
- Performed correlation analysis.
- Generated visualizations using Matplotlib and Seaborn.

## Key Findings

- The dataset contains 610 records and 7 columns.
- There are 5 numerical columns and 2 categorical columns.
- No missing values were found.
- No duplicate records were found.
- The average literacy rate is approximately 72.34%.
- The average sex ratio is approximately 945.
- Ranking and Population show a strong negative correlation of approximately -0.89.
- Growth values range from -21.57 to 131.81 and may require further investigation.
- Uttar Pradesh has the highest number of district records.

## Visualizations

The following visualizations were generated:

- Histograms for numerical columns.
- Correlation heatmap.
- Top 10 states based on district record count.

## Output Files

The `output` folder contains:

- `Ranking_distribution.png`
- `Population_distribution.png`
- `Growth_distribution.png`
- `Sex-Ratio_distribution.png`
- `Literacy_distribution.png`
- `correlation_heatmap.png`
- `top_10_states.png`

## Technologies Used

- Python
- Pandas
- Matplotlib
- Seaborn

## How to Run

1. Activate the virtual environment.
2. Install the required libraries.
3. Run the following command:

```bash
python eda_analysis.py
```

## Conclusion

Exploratory Data Analysis helped understand the structure, quality, and patterns of the Indian district dataset. Statistical summaries and visualizations provided useful insights into population, literacy, growth, sex ratio, and district distribution across states.

This analysis provides a foundation for further data analysis and machine learning tasks.