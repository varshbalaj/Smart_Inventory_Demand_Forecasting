import pandas as pd
import joblib

# Machine Learning Libraries
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ----------------------------------
# Load Dataset
# ----------------------------------
df = pd.read_csv("dataset/demand_forecasting.csv")

# ----------------------------------
# Convert Date Column
# ----------------------------------
df["Date"] = pd.to_datetime(df["Date"])

df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day

# Remove original Date column
df.drop("Date", axis=1, inplace=True)

# ----------------------------------
# Select Useful Features
# ----------------------------------
features = [
    "Store ID",
    "Product ID",
    "Category",
    "Region",
    "Inventory Level",
    "Units Sold",
    "Units Ordered",
    "Price",
    "Discount",
    "Weather Condition",
    "Promotion",
    "Competitor Pricing",
    "Seasonality",
    "Epidemic",
    "Year",
    "Month",
    "Day"
]

X = df[features]
y = df["Demand"]

# ----------------------------------
# Categorical & Numerical Columns
# ----------------------------------
categorical_features = [
    "Store ID",
    "Product ID",
    "Category",
    "Region",
    "Weather Condition",
    "Seasonality"
]

numerical_features = [
    "Inventory Level",
    "Units Sold",
    "Units Ordered",
    "Price",
    "Discount",
    "Promotion",
    "Competitor Pricing",
    "Epidemic",
    "Year",
    "Month",
    "Day"
]

# ----------------------------------
# Preprocessing
# ----------------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", StandardScaler(), numerical_features)
    ]
)

# ----------------------------------
# Pipeline
# ----------------------------------
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])

# ----------------------------------
# Train Test Split
# ----------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ----------------------------------
# Train Model
# ----------------------------------
model.fit(X_train, y_train)

print("=" * 50)
print("MODEL TRAINED SUCCESSFULLY")
print("=" * 50)

# ----------------------------------
# Prediction
# ----------------------------------
y_pred = model.predict(X_test)

# ----------------------------------
# Evaluation
# ----------------------------------
mae = mean_absolute_error(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred) ** 0.5
r2 = r2_score(y_test, y_pred)

print("\nModel Performance")
print("-" * 30)
print(f"MAE      : {mae:.2f}")
print(f"RMSE     : {rmse:.2f}")
print(f"R² Score : {r2:.4f}")

# ----------------------------------
# Save Model
# ----------------------------------
joblib.dump(model, "model.pkl")

print("\nModel saved successfully as model.pkl")