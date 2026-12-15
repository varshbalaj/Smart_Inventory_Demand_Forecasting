import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("dataset/demand_forecasting.csv")

# Top 10 Products by Demand
top_products = df.groupby("Product ID")["Demand"].sum().sort_values(ascending=False).head(10)

plt.figure(figsize=(10,5))
top_products.plot(kind="bar")
plt.title("Top 10 Products by Demand")
plt.xlabel("Product ID")
plt.ylabel("Total Demand")
plt.show()