import pandas as pd

# Load the dataset
df = pd.read_csv("dataset/demand_forecasting.csv")

# -------------------------------
# 1. Check Missing Values
# -------------------------------
print("Missing Values:")
print(df.isnull().sum())

# -------------------------------
# 2. Remove Duplicate Rows
# -------------------------------
df = df.drop_duplicates()
print("\nDuplicates Removed!")

# -------------------------------
# 3. Convert Date Column
# -------------------------------
df["Date"] = pd.to_datetime(df["Date"])

# -------------------------------
# 4. Check Data Types
# -------------------------------
print("\nData Types:")
print(df.dtypes)

# -------------------------------
# 5. Save Clean Dataset
# -------------------------------
df.to_csv("dataset/demand_forecasting.csv", index=False)

print("\nData Preprocessing Completed Successfully!")