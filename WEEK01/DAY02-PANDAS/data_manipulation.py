


import pandas as pd

# Load the Indian district dataset from CSV
df = pd.read_csv("data/india_data.csv")

# Clean Population column by removing commas and converting to integer
df["Population"] = (
    df["Population"]
    .str.replace(",", "", regex=False)
    .astype(int)
)

# Clean Growth column by removing percentage symbols and converting to float
df["Growth"] = (
    df["Growth"]
    .str.replace("%", "", regex=False)
    .str.strip()
    .astype(float)
)

# Display original dataset information
print("ORIGINAL DATASET")
print("----------------")
print("Dataset Shape:", df.shape)
print("Total Records:", len(df))

# 1. FILTER OPERATION
# Select districts where literacy is greater than 85%
high_literacy = df[df["Literacy"] > 85]

print("\n1. FILTER OPERATION")
print("------------------")
print(high_literacy.head(10))
print("Total districts with literacy above 85%:", len(high_literacy))

# 2. GROUPBY OPERATION
# Calculate average literacy rate for each state
state_literacy = df.groupby("State")["Literacy"].mean()

print("\n2. GROUPBY OPERATION")
print("-------------------")
print(state_literacy)

# 3. MERGE OPERATION
# Create two separate DataFrames containing district details and population
district_info = df[["District", "State"]]
population_info = df[["District", "State", "Population"]]

# Merge both DataFrames using District and State as common columns
merged_data = pd.merge(
    district_info,
    population_info,
    on=["District", "State"],
    how="inner"
)

print("\n3. MERGE OPERATION")
print("-----------------")
print(merged_data.head(10))
print("Merged Dataset Shape:", merged_data.shape)

# 4. PIVOT TABLE OPERATION
# Calculate average literacy rate for each state using a pivot table
pivot_result = pd.pivot_table(
    df,
    index="State",
    values="Literacy",
    aggfunc="mean"
)

print("\n4. PIVOT TABLE OPERATION")
print("-----------------------")
print(pivot_result)

# 5. LIST COMPREHENSION
# Convert unique state names into uppercase using list comprehension
state_names = [
    state.upper()
    for state in df["State"].dropna().unique()
]

print("\n5. LIST COMPREHENSION")
print("--------------------")
print(state_names)

# 6. LAMBDA FUNCTION
# Classify districts based on their literacy rate
df["Literacy_Level"] = df["Literacy"].apply(
    lambda value: "High" if value >= 85 else "Below 85"
)

print("\n6. LAMBDA FUNCTION")
print("-----------------")
print(df[["District", "Literacy", "Literacy_Level"]].head(10))

# Display missing value counts for data quality checking
print("\nMISSING VALUES")
print("--------------")
print(df.isnull().sum())
