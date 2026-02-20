import pickle
from models.random_forest_model import load_data, train_model

DATA_PATH = "data/electricity_theft_optimized.csv"
MODEL_PATH = "models/random_forest.pkl"

X, y, features = load_data(DATA_PATH)
rf, X_test, y_test = train_model(X, y)

# ✅ Save the trained model object, not predictions
with open(MODEL_PATH, "wb") as f:
    pickle.dump(rf, f)

print(f"✅ Model trained and saved at {MODEL_PATH}")
