






import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import logging

print("Model training script (v3 - Correct Time-Series Split) started...")
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- 1. Data Loading ---
cols = ['unit_number', 'time_in_cycles', 'setting_1', 'setting_2', 'setting_3']
cols += [f'sensor_{i}' for i in range(1, 20)] # 1 se 19 tak

try:
    train_df = pd.read_csv(
        r'D:\PredictiveMaintenance\archive\CMaps\test_FD001.txt',
        sep=' ', 
        header=None, 
        names=cols,
        usecols=range(len(cols))
    )
except FileNotFoundError:
    logging.error("train_FD001.txt not found. Did you move it?")
    exit()
except Exception as e:
    logging.error(f"Error reading file: {e}. Check file path and r'' string if on Windows.")
    exit()

logging.info("Data loaded successfully.")

# --- 2. Feature Engineering (RUL Calculation) ---
max_cycles = train_df.groupby('unit_number')['time_in_cycles'].max().reset_index()
max_cycles.columns = ['unit_number', 'max_cycles']
train_df = train_df.merge(max_cycles, on='unit_number', how='left')
train_df['RUL'] = train_df['max_cycles'] - train_df['time_in_cycles']
train_df = train_df.drop('max_cycles', axis=1)

# --- 3. Data Splitting (The Correct Way) ---
features = [col for col in train_df.columns if col.startswith('sensor_')]
target = 'RUL'

# We have 100 engines. Let's use 80 for training and 20 for testing.
split_unit = 80 

X_train = train_df[train_df['unit_number'] <= split_unit][features]
y_train = train_df[train_df['unit_number'] <= split_unit][target]

X_test = train_df[train_df['unit_number'] > split_unit][features]
y_test = train_df[train_df['unit_number'] > split_unit][target]

print(f"\nTotal engines: {train_df['unit_number'].nunique()}")
print(f"Training on engines 1 to {split_unit} (Data points: {len(X_train)})")
print(f"Testing on engines {split_unit + 1} to 100 (Data points: {len(X_test)})")

if X_test.empty:
    logging.error("Test data is empty. Check the split_unit logic.")
    exit()

# --- 4. Model Training ---
print(f"\nTraining model on {len(X_train)} data points...")

# We'll use the v2 settings which were powerful
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=None,
    random_state=42, 
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Model training complete.")

# --- 5. Model Evaluation ---
print("\n--- Model Performance (v3 - Realistic Score) ---")

# (A) Training Data
train_predictions = model.predict(X_train)
train_rmse = np.sqrt(mean_squared_error(y_train, train_predictions))
train_r2 = r2_score(y_train, train_predictions)
print(f"Training RMSE (Error): {train_rmse:.2f} cycles")
print(f"Training R² (Accuracy): {train_r2:.2%}")

# (B) Testing Data (This is the REAL score)
test_predictions = model.predict(X_test)
test_rmse = np.sqrt(mean_squared_error(y_test, test_predictions))
test_r2 = r2_score(y_test, test_predictions)
print(f"\nTesting RMSE (Error): {test_rmse:.2f} cycles")
print(f"Testing R² (Accuracy): {test_r2:.2%}")
print("------------------------------------------------\n")


# --- 6. Model Save ---
joblib.dump(model, 'failure_model.pkl')
print("Model saved as 'failure_model.pkl'")