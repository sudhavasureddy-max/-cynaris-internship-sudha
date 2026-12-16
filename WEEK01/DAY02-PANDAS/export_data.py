
import pandas as pd
import os

# Load the Indian district dataset
df = pd.read_csv("data/india_data.csv")

# Clean Population by removing commas and converting to integer
df["Population"] = (
    df["Population"]
    .str.replace(",", "", regex=False)
    .astype(int)
)

# Clean Growth by removing percentage symbols and converting to float
df["Growth"] = (
    df["Growth"]
    .str.replace("%", "", regex=False)
    .str.strip()
    .astype(float)
)

# Create the output folder if it does not exist
os.makedirs("output", exist_ok=True)

# Define CSV and Parquet output file paths
csv_path = "output/cleaned_india_data.csv"
parquet_path = "output/cleaned_india_data.parquet"

# Export the cleaned dataset into CSV and Parquet formats
df.to_csv(csv_path, index=False)
df.to_parquet(parquet_path, index=False)

# Calculate the file sizes in bytes
csv_size = os.path.getsize(csv_path)
parquet_size = os.path.getsize(parquet_path)

# Display export information
print("DATA EXPORT COMPLETED")
print("----------------------")

print("\nCSV File:")
print(csv_path)
print("File Size:", round(csv_size / 1024, 2), "KB")

print("\nParquet File:")
print(parquet_path)
print("File Size:", round(parquet_size / 1024, 2), "KB")

# Compare the sizes of CSV and Parquet files
print("\nFILE SIZE COMPARISON")

if csv_size > parquet_size:
    print("Parquet file is smaller.")
elif csv_size < parquet_size:
    print("CSV file is smaller.")
else:
    print("Both files have the same size.")
