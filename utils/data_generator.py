import pandas as pd
from pymongo import MongoClient

def generate_dataset_from_db(uri="mongodb://localhost:27017/", db_name="energyDB", collection_name="readings", output_path="features_from_db.csv"):
    # connect to MongoDB
    client = MongoClient(uri)
    db = client[db_name]
    collection = db[collection_name]

    # fetch all documents
    data = list(collection.find())

    # convert to DataFrame
    df = pd.DataFrame(data)

    # drop unnecessary fields
    df.drop(columns=["_id"], inplace=True, errors="ignore")

    # feature engineering
    df["power"] = df["voltage"] * df["current"]             # basic power feature
    df["energy_wh"] = df["power"].cumsum() / 3600           # approximate energy (Wh)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["time_diff_sec"] = df["timestamp"].diff().dt.total_seconds().fillna(0)
    df["rolling_mean_power"] = df["power"].rolling(window=3, min_periods=1).mean()
    df["rolling_std_power"] = df["power"].rolling(window=3, min_periods=1).std().fillna(0)

    # save as CSV
    df.to_csv(output_path, index=False)
    print(f"Dataset saved as {output_path}")

    client.close()
    return df

generate_dataset_from_db()