import pickle
import pandas as pd
import time
from utils.data_generator import IoTDataGenerator

def run_realtime_prediction(model_path, customer_id="C001"):
    # Load model
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    features = ["Voltage_V", "Current_A", "Power_W", "Energy_Wh", "Rolling_Mean_Power", "Rolling_Std_Power"]
    generator = IoTDataGenerator(customers=[customer_id])

    print("\n🚀 Real-time IoT stream started. Press Ctrl+C to stop.\n")

    try:
        for row in generator.stream():
            df_row = pd.DataFrame([row])[features]
            pred = model.predict(df_row)[0]

            label_color = "\033[92m" if pred == "Faithful" else "\033[91m"
            reset_color = "\033[0m"

            print(f"{row['Timestamp']} | {row['Customer_ID']} -> "
                  f"Predicted: {label_color}{pred}{reset_color} | "
                  f"V={row['Voltage_V']:.2f} V | "
                  f"I={row['Current_A']:.3f} A | "
                  f"P={row['Power_W']:.2f} W | "
                  f"E={row['Energy_Wh']:.4f} Wh")

            time.sleep(5)
    except KeyboardInterrupt:
        print("\n🛑 Streaming stopped by user.")
