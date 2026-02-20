import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

def load_data(path):
    df = pd.read_csv(path)
    features = ["Voltage_V","Current_A","Power_W","Energy_Wh","Rolling_Mean_Power","Rolling_Std_Power"]
    X = df[features]
    y = df["Label"]
    return X, y, features

def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.4, random_state=42, stratify=y
    )
    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X_train, y_train)
    return rf, X_test, y_test
