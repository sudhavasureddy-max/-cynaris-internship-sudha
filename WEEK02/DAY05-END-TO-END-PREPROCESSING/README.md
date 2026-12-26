# W2D5 – End-to-End Preprocessing Pipeline

## Objective
Perform an end-to-end preprocessing pipeline using the Titanic dataset.

## Dataset
- Dataset: Titanic
- Original records: 891
- Original columns: 12

## Tasks Completed
1. Loaded the Titanic dataset using Pandas.
2. Performed Exploratory Data Analysis (EDA).
3. Checked missing values and duplicate records.
4. Generated missing-value heatmap.
5. Generated survival distribution plot.
6. Generated correlation matrix.
7. Split data into training and testing sets.
8. Handled missing numerical values using median imputation.
9. Handled missing categorical values using mode imputation.
10. Encoded categorical features using OneHotEncoder.
11. Scaled numerical features using StandardScaler.
12. Used Scikit-Learn Pipeline and ColumnTransformer.
13. Exported the processed dataset as CSV.
14. Verified the final dataset.

## Final Results
- Processed dataset: 891 rows × 10 columns
- Training records: 712
- Testing records: 179
- Missing values: 0
- Program execution: Successful

## Project Files
- `titanic_preprocessing.py` – preprocessing code
- `titanic_processed.csv` – processed dataset
- `output.txt` – execution evidence
- `outputs/eda/` – EDA plots and statistics
- `SELF_REVIEW.md` – self-review checklist

## How to Run

```bash
python WEEK02/DAY05-END-TO-END-PREPROCESSING/titanic_preprocessing.py
```

## Conclusion
Successfully completed the Titanic end-to-end preprocessing pipeline using Pandas, NumPy, and Scikit-Learn. The dataset was explored, cleaned, encoded, scaled, and exported into an ML-ready CSV file.

## Tools Used
- Python
- NumPy
- Pandas
- Scikit-Learn
- Matplotlib
- Seaborn