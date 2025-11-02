from flask import Flask, render_template, request, jsonify
from flask_cors import CORS, cross_origin
import pickle
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)
CORS(app)

# === File paths ===
MODEL_PATH = 'LinearRegressionModel.pkl'
DATA_PATH = 'Cleaned_Car_data.csv'

# === Load model and dataset safely ===
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"❌ Model file not found: {MODEL_PATH}")
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"❌ CSV file not found: {DATA_PATH}")

# Load model (try joblib first, fallback to pickle)
try:
    model = joblib.load(MODEL_PATH)
except Exception:
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)

# Load dataset
car = pd.read_csv(DATA_PATH)

# === Home Route ===
@app.route('/', methods=['GET'])
def index():
    companies = sorted(car['company'].dropna().unique().tolist())
    car_models = sorted(car['name'].dropna().unique().tolist())
    years = sorted(car['year'].dropna().unique().tolist(), reverse=True)
    fuel_types = sorted(car['fuel_type'].dropna().unique().tolist())

    companies.insert(0, 'Select Company')
    return render_template('index.html',
                           companies=companies,
                           car_models=car_models,
                           years=years,
                           fuel_types=fuel_types)

# === Prediction Route ===
@app.route('/predict', methods=['POST'])
def predict():
    try:
        company = request.form['company']
        car_model = request.form['car_models']
        year = int(request.form['year'])
        fuel_type = request.form['fuel_type']
        driven = float(request.form['kilo_driven'])

        # Prediction logic
        sample = pd.DataFrame([[car_model, company, year, driven, fuel_type]],
                              columns=['name', 'company', 'year', 'kms_driven', 'fuel_type'])

        prediction = model.predict(sample)
        output = round(prediction[0], 2)

        # Render same page again with prediction value
        return render_template(
            'index.html',
            companies=sorted(car['company'].dropna().unique()),
            car_models=sorted(car['name'].dropna().unique()),
            years=sorted(car['year'].dropna().unique(), reverse=True),
            fuel_types=sorted(car['fuel_type'].dropna().unique()),
            prediction=f"{output:,.2f}"
        )

    except Exception as e:
        import traceback; traceback.print_exc()
        return render_template(
            'index.html',
            companies=sorted(car['company'].dropna().unique()),
            car_models=sorted(car['name'].dropna().unique()),
            years=sorted(car['year'].dropna().unique(), reverse=True),
            fuel_types=sorted(car['fuel_type'].dropna().unique()),
            prediction=f"Error: {str(e)}"
        )


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
