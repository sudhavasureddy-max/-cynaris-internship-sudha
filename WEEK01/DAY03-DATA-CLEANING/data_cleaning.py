import pandas as pd

# Load the original dataset
df = pd.read_csv("WEEK01/DAY02-PANDAS/data/india_data.csv")

print("ORIGINAL DATA")
print("-------------")
print(df.dtypes)

# Remove commas from Population and convert it into integer
df["Population"] = (
    df["Population"]
    .str.replace(",", "", regex=False)
    .astype(int)
)

# Remove percentage symbol from Growth and convert it into float
df["Growth"] = (
    df["Growth"]
    .str.replace("%", "", regex=False)
    .str.strip()
    .astype(float)
)

# Remove extra spaces from District and State
df["District"] = df["District"].str.strip()
df["State"] = df["State"].str.strip()

print("\nCLEANED DATA TYPES")
print("------------------")
print(df.dtypes)

print("\nCLEANED FIRST 10 ROWS")
print("---------------------")
print(df.head(10))