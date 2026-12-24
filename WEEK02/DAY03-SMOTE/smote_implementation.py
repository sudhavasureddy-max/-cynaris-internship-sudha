
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from collections import Counter

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

X, y = make_classification(
    n_samples=1000,
    n_features=5,
    n_informative=3,
    n_redundant=0,
    n_classes=2,
    weights=[0.90, 0.10],
    random_state=42
)

df = pd.DataFrame(
    X,
    columns=[
        "Feature_1",
        "Feature_2",
        "Feature_3",
        "Feature_4",
        "Feature_5"
    ]
)

df["Target"] = y

print("Dataset Shape:", df.shape)

print("\nOriginal Class Distribution:")
print(df["Target"].value_counts().sort_index())

print("\nMissing Values:")
print(df.isnull().sum())

X = df.drop("Target", axis=1)
y = df["Target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nTraining Class Distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting Class Distribution:")
print(y_test.value_counts().sort_index())

class_counts = Counter(y_train)

minority_class = min(class_counts, key=class_counts.get)
majority_class = max(class_counts, key=class_counts.get)

print("\nMinority Class:", minority_class)
print("Majority Class:", majority_class)

n_synthetic = (
    class_counts[majority_class] - class_counts[minority_class]
)

minority_indices = np.where(
    y_train.values == minority_class
)[0]

neighbors = NearestNeighbors(n_neighbors=6)

neighbors.fit(X_train_scaled[minority_indices])

neighbor_indices = neighbors.kneighbors(
    X_train_scaled[minority_indices],
    return_distance=False
)

synthetic_samples = []

np.random.seed(42)

for _ in range(n_synthetic):

    random_index = np.random.randint(
        0, len(minority_indices)
    )

    sample = X_train_scaled[
        minority_indices[random_index]
    ]

    neighbor_position = np.random.randint(1, 6)

    neighbor = X_train_scaled[
        minority_indices[
            neighbor_indices[random_index, neighbor_position]
        ]
    ]

    alpha = np.random.random()

    synthetic_sample = sample + alpha * (neighbor - sample)

    synthetic_samples.append(synthetic_sample)

synthetic_samples = np.array(synthetic_samples)

X_resampled = np.vstack([
    X_train_scaled,
    synthetic_samples
])

synthetic_labels = np.full(
    len(synthetic_samples),
    fill_value=minority_class,
    dtype=int
)

y_resampled = np.concatenate([
    y_train.values,
    synthetic_labels
])

print("\nClass Distribution After SMOTE:")
print(pd.Series(y_resampled).value_counts().sort_index())

model = LogisticRegression(random_state=42)

model.fit(X_resampled, y_resampled)

y_pred = model.predict(X_test_scaled)

print("\nModel Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

before = y_train.value_counts().sort_index()
after = pd.Series(y_resampled).value_counts().sort_index()

classes = [str(class_name) for class_name in before.index]

x = np.arange(len(classes))
width = 0.35

plt.figure(figsize=(8, 5))

plt.bar(
    x - width / 2,
    before.values,
    width,
    label="Before SMOTE"
)

plt.bar(
    x + width / 2,
    after.values,
    width,
    label="After SMOTE"
)

plt.title("Class Distribution Before and After SMOTE")
plt.xlabel("Classes")
plt.ylabel("Number of Samples")
plt.xticks(x, classes)
plt.legend()
plt.tight_layout()

plt.savefig(
    "WEEK02/DAY03-SMOTE/output/smote_comparison.png"
)

plt.show()

print("\nChart saved successfully!")
