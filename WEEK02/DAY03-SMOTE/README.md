# W2D3 – Handling Imbalanced Data using SMOTE

## Project Overview

This project demonstrates how to handle imbalanced classification data using SMOTE (Synthetic Minority Over-sampling Technique).

SMOTE generates synthetic samples for the minority class to balance the dataset and improve classification performance.

## Objectives

- Generate an imbalanced classification dataset.
- Identify majority and minority classes.
- Check missing values.
- Split the dataset into training and testing sets.
- Apply SMOTE to training data.
- Train a Logistic Regression model.
- Evaluate model performance.

## Technologies Used

- Python 3.11
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## Implementation

1. Generate an imbalanced classification dataset.
2. Check class distribution.
3. Split the dataset.
4. Scale the features.
5. Apply SMOTE to training data.
6. Train a Logistic Regression model.
7. Evaluate the model using classification metrics.
8. Visualize class distribution before and after SMOTE.

## Results

- Total dataset samples: 1000
- Training samples before SMOTE: 800
- Class 0 after SMOTE: 715
- Class 1 after SMOTE: 715
- Model accuracy: 95.5%
- Minority-class recall: 90%

## Output

The comparison chart is saved at:

`output/smote_comparison.png`

## How to Run

```bash
python smote_implementation.py
```

## Conclusion

SMOTE successfully balanced the training dataset by generating synthetic minority-class samples.

The Logistic Regression model was evaluated using accuracy, precision, recall, F1-score and confusion matrix.