gitfrom flask import Flask, jsonify
import pandas as pd
import pickle
import threading
from flask_cors import CORS
import numpy as np

app = Flask(__name__)
CORS(app)

# Paths
MODEL_PATH = "models/random_forest.pkl"
DATA_PATH = "utils/features_from_db.csv"

# Load model
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# Load CSV
df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip()

rename_map = {
    "voltage": "Voltage_V",
    "current": "Current_A",
    "power": "Power_W",
    "energy_wh": "Energy_Wh",
    "rolling_mean_power": "Rolling_Mean_Power",
    "rolling_std_power": "Rolling_Std_Power"
}
df = df.rename(columns=rename_map)

feature_columns = [
    "Voltage_V", "Current_A", "Power_W",
    "Energy_Wh", "Rolling_Mean_Power", "Rolling_Std_Power"
]

# Thread-safe index
row_index = 0
index_lock = threading.Lock()

@app.route("/prediction/latest", methods=["GET"])
def predict_next_row():
    global row_index

    with index_lock:
        if row_index >= len(df):
            return jsonify({"message": "No more rows to predict"}), 404

        row = df.iloc[row_index]

        # Create DataFrame with column names to match training features
        X = pd.DataFrame([row[feature_columns].values], columns=feature_columns)

        # Predict
        prediction_raw = model.predict(X)[0]

        # Normalize prediction to int if numeric, else string label
        try:
            # handles numpy integers and strings that represent ints
            prediction_processed = int(prediction_raw)
        except Exception:
            prediction_processed = str(prediction_raw)

        # Build response with JSON-serializable types
        response = {
            "Voltage_V": float(row["Voltage_V"]),
            "Current_A": float(row["Current_A"]),
            "Power_W": float(row["Power_W"]),
            "Energy_Wh": float(row["Energy_Wh"]),
            "Rolling_Mean_Power": float(row["Rolling_Mean_Power"]),
            "Rolling_Std_Power": float(row["Rolling_Std_Power"]),
            "Prediction": prediction_processed,
            "index": int(row_index)
        }

        row_index += 1

    return jsonify(response)

if __name__ == "__main__":
    # bind to all interfaces so localhost resolves reliably
    app.run(debug=True, host="0.0.0.0", port=8000)
