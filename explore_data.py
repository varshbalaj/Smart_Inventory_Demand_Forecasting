import pandas as pd

# Load the dataset
df = pd.read_csv("dataset/demand_forecasting.csv")

# 1. Display the first 5 rows
print("========== FIRST 5 ROWS ==========")
print(df.head())

# 2. Display the shape of the dataset
print("\n========== DATASET SHAPE ==========")
print(df.shape)

# 3. Display column names
print("\n========== COLUMN NAMES ==========")
print(df.columns)

# 4. Display dataset information
print("\n========== DATASET INFO ==========")
df.info()

# 5. Check missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# 6. Display summary statistics
print("\n========== SUMMARY STATISTICS ==========")
print(df.describe())