
import pandas as pd

df = pd.read_csv("WEEK01/DAY02-PANDAS/data/india_data.csv")

# Display dataset information
print("DATASET LOADING")
print("----------------")

# Display the number of rows and columns
print("Dataset Shape:", df.shape)

# Display column names
print("\nCOLUMN NAMES")
print("------------")
print(df.columns.tolist())

# Display data types
print("\nDATA TYPES")
print("----------")
print(df.dtypes)

# Display the first 10 rows
print("\nFIRST 10 ROWS")
print("-------------")
print(df.head(10))

# Display the last 5 rows
print("\nLAST 5 ROWS")
print("------------")
print(df.tail())

