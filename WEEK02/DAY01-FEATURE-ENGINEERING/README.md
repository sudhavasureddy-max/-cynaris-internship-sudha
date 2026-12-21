# W2D1 – Feature Engineering and Encoding

## Project Overview

This project demonstrates feature engineering techniques using Python, Pandas, NumPy, and Scikit-learn. It focuses on encoding categorical variables, scaling numerical features, and selecting important features for machine learning.

## Dataset

**Dataset:** Student Performance Dataset

**File:** `data/student_performance.csv`

**Records:** 10

**Columns:** 7

The dataset contains gender, study method, parental education, study hours, attendance, previous score, and final score.

## Tasks Completed

### 1. Categorical Encoding

Implemented three encoding techniques:

- **Label Encoding:** Converts gender categories into numerical labels.
- **One-Hot Encoding:** Converts study methods into separate binary columns.
- **Ordinal Encoding:** Converts parental education levels into ordered numerical values.

### 2. Feature Scaling

Implemented three scaling techniques:

- **StandardScaler:** Standardizes features using mean and standard deviation.
- **MinMaxScaler:** Scales values into a range between 0 and 1.
- **RobustScaler:** Uses median and interquartile range and is less sensitive to outliers.

Generated a boxplot comparison to visualize the scaling results.

### 3. Feature Selection

Used `SelectKBest` with `f_regression` to identify the five highest-scoring features.

The selected features are:

1. Previous_Score
2. Attendance
3. Study_Hours
4. Study_Method_Online
5. Gender

Previous score and attendance received high scores, indicating strong relationships with the target variable in this sample dataset.

## Project Structure

```text
DAY01-FEATURE-ENGINEERING/
│
├── data/
│   └── student_performance.csv
│
├── output/
│   ├── feature_selection_results.csv
│   ├── scaling_comparison.png
│   └── top_5_features.png
│
├── feature_engineering.py
├── requirements.txt
└── README.md
```

## How to Run

Install the required packages:

```bash
pip install -r requirements.txt
```

Run the Python script:

```bash
python feature_engineering.py
```

## Tools and Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn

## Learning Outcomes

- Understood categorical encoding techniques.
- Learned numerical feature scaling.
- Compared StandardScaler, MinMaxScaler, and RobustScaler.
- Applied SelectKBest for feature selection.
- Created visualizations to understand feature transformations.

## Limitations

The dataset contains only 10 sample records. Therefore, the selected features and scores are for learning and demonstration purposes and should not be treated as reliable real-world conclusions.

In a real machine learning workflow, data should be split into training and testing sets before fitting preprocessing and feature-selection methods to avoid data leakage.
