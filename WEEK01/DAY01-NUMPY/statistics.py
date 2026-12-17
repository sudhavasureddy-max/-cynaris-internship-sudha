import numpy as np
import csv
from pathlib import Path

# Read CSV file
file_path = Path(__file__).with_name("Iris.csv")

rows = []

with open(file_path, "r") as file:
    reader = csv.DictReader(file)

    for row in reader:
        values = [
            float(row["SepalLengthCm"]),
            float(row["SepalWidthCm"]),
            float(row["PetalLengthCm"]),
            float(row["PetalWidthCm"])
        ]
        rows.append(values)

# Convert into NumPy array
data = np.array(rows)

print("Dataset Shape:", data.shape)

# Mean
print("\nMean:")
print(np.mean(data, axis=0))

# Standard Deviation
print("\nStandard Deviation:")
print(np.std(data, axis=0))

# Correlation
print("\nCorrelation:")
print(np.corrcoef(data, rowvar=False))