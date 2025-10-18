import requests
import pandas as pd
import time
import json

print("Starting Vehicle Simulator...")

# --- 1. Load Simulation Data ---
cols = ['unit_number', 'time_in_cycles', 'setting_1', 'setting_2', 'setting_3']
# !!!!! CHANGE 1: `cols` list ko bhi 19 tak rakho (aur baaki settings) !!!!!
# Hum columns ko explicitly define karenge jo exist karte hain
cols = ['unit_number', 'time_in_cycles', 'setting_1', 'setting_2', 'setting_3']
cols += [f'sensor_{i}' for i in range(1, 20)] # 1 se 19 tak

# Load Test Data
try:
    # `names=cols` ka use karke hum sirf wahi column read karenge jo humein chahiye
    # `usecols=range(len(cols))` ensure karta hai ki extra columns ignore ho jaayein
    test_df = pd.read_csv(
        'D:/PredictiveMaintenance/archive/CMaps/test_FD001.txt', 
        sep=' ', 
        header=None, 
        names=cols,
        usecols=range(len(cols)) # Yeh line extra columns ko ignore kar degi
    )
    
    # Ab `sensor_cols` list bhi 19 tak banegi
    sensor_cols = [f'sensor_{i}' for i in range(1, 20)] # 1 se 19 tak
    
    engine_data = test_df[test_df['unit_number'] == 1][sensor_cols]
    
    print(f"Loaded simulation data for Unit 1. Total cycles: {len(engine_data)}")

except FileNotFoundError:
    print("Error: 'test_FD001.txt' not found. Please download it.")
    exit()
except Exception as e:
    print(f"Error loading data: {e}")
    exit()


# --- 2. Simulation Loop ---
API_URL = "http://127.0.0.1:8000/ingest/"
SIMULATION_SPEED_SECONDS = 2 

print(f"Starting simulation... Sending data to {API_URL} every {SIMULATION_SPEED_SECONDS} seconds.")

# (Baki ka simulation loop code 100% same hai)
for index, row in engine_data.iterrows():
    payload = row.to_dict()
    
    try:
        response = requests.post(API_URL, json=payload)
        
        if response.status_code == 200:
            result = response.json()
            rul = result.get('predicted_rul')
            alert = result.get('alert_triggered')
            
            if alert:
                print(f"\033[91mCYCLE {index+1}: ALERT! Predicted RUL: {rul} days\033[0m")
            else:
                print(f"\033[92mCYCLE {index+1}: OK. Predicted RUL: {rul} days\033[0m")
                
        else:
            print(f"\033[93mCYCLE {index+1}: Error from server. Status: {response.status_code}, Detail: {response.text}\033[0m")
    
    except requests.exceptions.ConnectionError:
        print("\033[91mError: Cannot connect to server. Is main.py running?\033[0m")
        time.sleep(5) 
    
    except Exception as e:
        print(f"An error occurred: {e}")

    time.sleep(SIMULATION_SPEED_SECONDS)

print("Simulation complete.")







