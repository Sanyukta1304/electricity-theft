import pandas as pd
import pickle

# Paths
MODEL_PATH = "models/random_forest.pkl"
DATA_PATH = "utils/features_from_db.csv"

# Load model
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# Load CSV
df = pd.read_csv(DATA_PATH)
print(df)
df.columns = df.columns.str.strip()

# Rename lowercase columns to match model training
rename_map = {
    "voltage": "Voltage_V",
    "current": "Current_A",
    "power": "Power_W",
    "energy_wh": "Energy_Wh",
    "rolling_mean_power": "Rolling_Mean_Power",
    "rolling_std_power": "Rolling_Std_Power"
}
df = df.rename(columns=rename_map)

# Select features used in model
feature_columns = [
    "Voltage_V", "Current_A", "Power_W",
    "Energy_Wh", "Rolling_Mean_Power", "Rolling_Std_Power"
]
X = df[feature_columns]

# Predict
predictions = model.predict(X)
df["Prediction"] = predictions

# Print all predictions
for i, row in df.iterrows(): 
    print(f"Index: {row['index']}, Prediction: {row['Prediction']}")


# Save output
# df.to_csv("predicted_results.csv", index=False)
