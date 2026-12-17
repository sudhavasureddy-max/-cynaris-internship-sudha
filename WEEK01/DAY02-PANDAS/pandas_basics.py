
import pandas as pd

# Load the Indian district dataset
df = pd.read_csv("data/india_data.csv")

# Display the original dataset shape
print("ORIGINAL DATASET")
print("----------------")
print("Dataset Shape:", df.shape)

# Display the original column data types
print("\nORIGINAL COLUMN DATA TYPES")
print("--------------------------")
print(df.dtypes)

# Display the first 10 rows
print("\nFIRST 10 ROWS")
print("-------------")
print(df.head(10))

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

# Display the cleaned dataset information
print("\nCLEANED DATASET")
print("---------------")
print("Dataset Shape:", df.shape)

# Display updated column data types
print("\nCLEANED COLUMN DATA TYPES")
print("-------------------------")
print(df.dtypes)

# Display the first 10 cleaned rows
print("\nFIRST 10 CLEANED ROWS")
print("---------------------")
print(df.head(10))

# Check for missing values
print("\nMISSING VALUES")
print("--------------")
print(df.isnull().sum())
