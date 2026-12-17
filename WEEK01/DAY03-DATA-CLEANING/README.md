# Week 01 - Day 03: Data Loading, Cleaning & Inspection

## Project Objective
To load, clean, and inspect an Indian district dataset using Python and Pandas.

## Tools Used
- Python
- Pandas
- VS Code

## Dataset
- File: `india_data.csv`
- Total Records: 610
- Total Columns: 7

## Tasks Completed

### 1. Data Loading
- Loaded the Indian district CSV dataset.
- Checked dataset shape.
- Displayed column names and data types.
- Displayed the first 10 and last 5 records.

### 2. Data Cleaning
- Removed commas from Population.
- Converted Population from text to integer.
- Removed percentage symbols from Growth.
- Converted Growth from text to float.
- Removed unnecessary spaces from District and State.

### 3. Data Inspection
- Checked missing values.
- Checked duplicate records.
- Generated statistical summaries.
- Counted unique districts and states.
- Calculated total and average population.

## Results
- Dataset shape: 610 rows × 7 columns.
- Missing values: 0.
- Duplicate records: 0.
- Unique districts: 604.
- Unique states/UTs: 35.
- Population data successfully converted to integer.
- Growth data successfully converted to float.

## Project Files
- `data_loading.py`
- `data_cleaning.py`
- `data_inspection.py`
- `README.md`

## Conclusion
Successfully completed data loading, cleaning, and inspection using Pandas. The dataset is now easier to understand and suitable for further data analysis.