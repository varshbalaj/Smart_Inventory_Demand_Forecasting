import joblib
import pandas as pd

# Load trained model
model = joblib.load("model.pkl")

# Sample input data
new_data = pd.DataFrame({
    "Store ID": ["S001"],
    "Product ID": ["P001"],
    "Category": ["Groceries"],
    "Region": ["North"],
    "Inventory Level": [150],
    "Units Sold": [120],
    "Units Ordered": [140],
    "Price": [50.5],
    "Discount": [10],
    "Weather Condition": ["Sunny"],
    "Promotion": [1],
    "Competitor Pricing": [48.5],
    "Seasonality": ["Summer"],
    "Epidemic": [0],
    "Year": [2023],
    "Month": [7],
    "Day": [15]
})

# Predict demand
prediction = model.predict(new_data)

print("Predicted Demand:", prediction[0])