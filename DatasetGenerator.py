import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# -----------------------------------
# Parameters
# -----------------------------------
num_rows = 5000
num_customers = 10
interval = 5  # seconds
customers = [f"C{str(i).zfill(3)}" for i in range(1, num_customers + 1)]
start_time = datetime(2025, 1, 1, 0, 0, 0)

# -----------------------------------
# Step 1: Generate timestamps & customers
# -----------------------------------
timestamps = [start_time + timedelta(seconds=i * interval) for i in range(num_rows)]
customer_ids = np.random.choice(customers, size=num_rows, replace=True)

# -----------------------------------
# Step 2: Faithful vs Unfaithful logic
# -----------------------------------
labels = []
voltage = []
current = []

for cust in customer_ids:
    lbl = np.random.choice(["Faithful", "Unfaithful"], p=[0.7, 0.3])
    labels.append(lbl)

    # Base voltage around 260 V (from your ESP32)
    if lbl == "Faithful":
        v = np.random.normal(259.9, 3)
        c = np.random.uniform(0.05, 0.08) + np.random.normal(0, 0.005)  # small load
    else:
        # Theft → abnormal pattern: sudden rise/drop or unstable current
        theft_case = np.random.choice(["spike", "drop", "noise"], p=[0.4, 0.4, 0.2])
        if theft_case == "spike":
            v = np.random.normal(259.9, 8)
            c = np.random.uniform(0.2, 0.5)
        elif theft_case == "drop":
            v = np.random.normal(250, 8)
            c = np.random.uniform(0.01, 0.03)
        else:  # noisy current pattern
            v = np.random.normal(260, 10)
            c = np.random.uniform(0.05, 0.08) + np.random.normal(0, 0.04)
    voltage.append(v)
    current.append(max(c, 0))

voltage = np.array(voltage)
current = np.array(current)

# -----------------------------------
# Step 3: Compute power and energy
# -----------------------------------
power = voltage * current

df = pd.DataFrame({
    "Timestamp": timestamps,
    "Customer_ID": customer_ids,
    "Voltage_V": voltage,
    "Current_A": current,
    "Power_W": power,
    "Label": labels
})

df["Energy_Wh"] = df.groupby("Customer_ID")["Power_W"].transform(lambda x: x.cumsum() * (interval / 3600))

# -----------------------------------
# Step 4: Rolling features
# -----------------------------------
def rolling_features(group):
    group = group.sort_values("Timestamp")
    group["Rolling_Mean_Power"] = group["Power_W"].rolling(5, min_periods=1).mean()
    group["Rolling_Std_Power"] = group["Power_W"].rolling(5, min_periods=1).std().fillna(0)
    return group

df = df.groupby("Customer_ID", group_keys=False).apply(rolling_features)

# -----------------------------------
# Step 5: Save
# -----------------------------------
df.to_csv("data/electricity_theft_optimized.csv", index=False)
print("✅ Dataset generated: data/electricity_theft_optimized.csv")
