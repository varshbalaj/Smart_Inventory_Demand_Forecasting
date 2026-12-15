from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained model
model = joblib.load("model.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    data = pd.DataFrame({
        "Store ID": [request.form['store_id']],
        "Product ID": [request.form['product_id']],
        "Category": [request.form['category']],
        "Region": [request.form['region']],
        "Inventory Level": [float(request.form['inventory'])],
        "Units Sold": [float(request.form['units_sold'])],
        "Units Ordered": [float(request.form['units_ordered'])],
        "Price": [float(request.form['price'])],
        "Discount": [float(request.form['discount'])],
        "Weather Condition": [request.form['weather']],
        "Promotion": [int(request.form['promotion'])],
        "Competitor Pricing": [float(request.form['competitor_price'])],
        "Seasonality": [request.form['seasonality']],
        "Epidemic": [int(request.form['epidemic'])],
        "Year": [int(request.form['year'])],
        "Month": [int(request.form['month'])],
        "Day": [int(request.form['day'])]
    })

    prediction = model.predict(data)[0]

    # Prevent negative prediction
    prediction = max(0, prediction)

    inventory = float(request.form['inventory'])
    order_qty = max(0, round(prediction - inventory))

    return render_template(
        'index.html',
        prediction=123,
        order_qty=45
    )

if __name__ == '__main__':
    app.run(debug=True)