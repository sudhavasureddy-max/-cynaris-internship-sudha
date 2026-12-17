import pandas as pd

# Load the cleaned dataset
df = pd.read_csv("WEEK01/DAY02-PANDAS/data/india_data.csv")

# Clean Population and Growth
df["Population"] = (
    df["Population"].str.replace(",", "", regex=False).astype(int)
)

df["Growth"] = (
    df["Growth"].str.replace("%", "", regex=False).str.strip().astype(float)
)

print("DATASET INSPECTION")
print("==================")

# 1. Dataset shape
print("\n1. DATASET SHAPE")
print(df.shape)

# 2. Missing values
print("\n2. MISSING VALUES")
print(df.isnull().sum())

# 3. Duplicate records
print("\n3. DUPLICATE RECORDS")
print(df.duplicated().sum())

# 4. Statistical summary
print("\n4. STATISTICAL SUMMARY")
print(df.describe())

# 5. Unique values
print("\n5. UNIQUE DISTRICTS")
print(df["District"].nunique())

print("\n6. UNIQUE STATES")
print(df["State"].nunique())

# 7. Population summary
print("\n7. POPULATION SUMMARY")
print("Total Population:", df["Population"].sum())
print("Average Population:", df["Population"].mean())

print("\nINSPECTION COMPLETED")