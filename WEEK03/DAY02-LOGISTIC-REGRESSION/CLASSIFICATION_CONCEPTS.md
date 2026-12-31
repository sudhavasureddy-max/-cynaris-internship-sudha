# Logistic Regression Concepts

## 1. Sigmoid Function

The sigmoid function converts a model output into a probability between 0 and 1.

\[
\sigma(z)=\frac{1}{1+e^{-z}}
\]

## 2. Decision Boundary

A decision boundary is the threshold used to convert predicted probabilities into classes.

- Probability greater than or equal to 0.5: Class 1
- Probability below 0.5: Class 0

## 3. Binary Classification

Binary classification predicts one of two possible classes.

Example: Predicting whether a tumor is malignant or benign.

## 4. Multiclass Classification

Multiclass classification predicts one class from three or more possible classes.

Example: Classifying flowers into Setosa, Versicolor and Virginica.

Logistic Regression can handle multiclass classification using strategies such as multinomial classification.

## 5. Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix