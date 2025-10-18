import pandas as pd
import sqlite3
import logging
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tools.sm_exceptions import ValueWarning
import warnings

# Warnings ko suppress karo
warnings.simplefilter('ignore', ValueWarning)
warnings.simplefilter('ignore', UserWarning)


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
DB_PATH = "main.db"
FORECAST_DAYS = 7 # Agle 7 din ka forecast karo

def generate_demand_forecast():
    """
    (Goal 4) Generates a service demand forecast using time-series analysis.
    """
    logging.info("[ForecastAgent] Connecting to database...")
    try:
        conn = sqlite3.connect(DB_PATH)
        alerts_df = pd.read_sql_query("SELECT timestamp FROM alerts", conn)
        conn.close()

        if alerts_df.empty or len(alerts_df) < 5: # Model ko thoda data chahiye
            logging.warning(f"[ForecastAgent] Not enough data ({len(alerts_df)} alerts) to generate forecast.")
            return

        logging.info(f"[ForecastAgent] Analyzing {len(alerts_df)} alerts for time-series forecast...")

        # --- Time-Series Data Prep ---
        
        alerts_df['timestamp'] = pd.to_datetime(alerts_df['timestamp'], format='mixed')
        
        # Alerts ko har din group karo (daily demand)
        daily_demand = alerts_df.set_index('timestamp').resample('D').size().rename('failures')
        
        # Ensure data is continuous (fill missing days with 0 failures)
        daily_demand = daily_demand.asfreq('D', fill_value=0)
        
        if len(daily_demand) < 5:
             logging.warning(f"[ForecastAgent] Not enough daily data points to forecast.")
             return

        # --- Model Training (ARIMA) ---
        # (p,d,q) parameters - simple values for this demo
        # (1,1,0) = Autoregressive(1), Integrated(1), Moving Average(0)
        try:
            model = ARIMA(daily_demand, order=(1, 1, 0))
            model_fit = model.fit()
            
            # --- Forecasting ---
            logging.info(f"[ForecastAgent] Forecasting demand for next {FORECAST_DAYS} days...")
            forecast = model_fit.forecast(steps=FORECAST_DAYS)
            
            # --- Report Generation ---
            print("\n=================================================")
            print("       Service Demand Forecast Report")
            print("=================================================")
            print("\nHistorical Daily Failures (Last 5 days):")
            print(daily_demand.tail(5).to_string())
            print("\n-------------------------------------------------")
            print(f"Predicted Failures (Next {FORECAST_DAYS} days):")
            
            # Predictions ko round karo
            forecast = forecast.apply(lambda x: round(x, 0))
            print(forecast.to_string())
            print("-------------------------------------------------")
            print("* Action: Inform service centers and inventory to prepare for this demand.")
            print("=================================================\n")

            # --- Plot Generation ---
            plt.figure(figsize=(10, 6))
            plt.plot(daily_demand, label='Historical Daily Failures')
            plt.plot(forecast, label=f'Forecasted Failures', linestyle='--', color='red')
            plt.title('Service Demand Forecast')
            plt.xlabel('Date')
            plt.ylabel('Number of Failures')
            plt.legend()
            plt.grid(True)
            plt.savefig('demand_forecast.png')
            
            logging.info("[ForecastAgent] 'demand_forecast.png' generated successfully.")

        except Exception as e:
            logging.error(f"[ForecastAgent] ARIMA model failed: {e}. Data might be too simple.")
            print(f"\n[ForecastAgent] Could not generate forecast. Error: {e}")

    except Exception as e:
        logging.error(f"[ForecastAgent] Failed to generate forecast: {e}")

if __name__ == "__main__":
    generate_demand_forecast()