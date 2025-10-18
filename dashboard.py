import streamlit as st
import requests
import pandas as pd
import os # YEH ADD KARO

# API ka base URL (hamara backend) - YEH LINE BADLO
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

# --- Page Setup ---
st.set_page_config(
    page_title="Service Center Dashboard",
    page_icon="📊",
    layout="wide" # Poori width use karo
)

# --- Title ---
st.title("📊 Service Center Dashboard")
st.markdown("Real-time analytics on predictive maintenance alerts and service demand.")

# --- Data Loading Function ---
@st.cache_data(ttl=60) # Har 60 seconds mein data refresh karo
def load_data():
    try:
        analytics_res = requests.get(f"{API_BASE_URL}/analytics-report")
        forecast_res = requests.get(f"{API_BASE_URL}/demand-forecast")
        
        analytics_data = analytics_res.json() if analytics_res.status_code == 200 else None
        forecast_data = forecast_res.json() if forecast_res.status_code == 200 else None
        
        return analytics_data, forecast_data
    except requests.exceptions.ConnectionError:
        return None, None

# --- Load Data ---
analytics, forecast = load_data()

if not analytics or not forecast:
    st.error("❌ Could not connect to backend server. Is main.py running?")
else:
    st.success("✅ Connected to backend. Data is live.")
    
    st.markdown("---")
    
    # --- Section 1: Key Metrics (KPIs) ---
    st.header("Key Performance Indicators (KPIs)")
    
    col1, col2, col3 = st.columns(3)
    col1.metric(
        label="Total Alerts Generated", 
        value=analytics.get("total_alerts", 0)
    )
    col2.metric(
        label="Services Booked", 
        value=analytics.get("total_booked", 0)
    )
    col3.metric(
        label="Customer Booking Rate", 
        value=f"{analytics.get('booking_rate', 0)} %"
    )
    
    st.markdown("---")
    
    # --- Section 2: Forecast & RCA ---
    col1, col2 = st.columns(2)
    
    with col1:
        # --- Demand Forecast (Goal 4) ---
        st.header("📈 7-Day Demand Forecast")
        
        hist_df = pd.DataFrame(forecast.get("historical_data", []))
        fcst_df = pd.DataFrame(forecast.get("forecast_data", []))
        
        if not hist_df.empty and not fcst_df.empty:
            # Dono dataframes ko chart ke liye combine karo
            hist_df['type'] = 'Historical'
            
            fcst_df.rename(columns={'predicted_failures': 'failures'}, inplace=True)
            fcst_df['type'] = 'Forecast'
            
            chart_data = pd.concat([hist_df.tail(30), fcst_df]).reset_index()
            chart_data['date'] = pd.to_datetime(chart_data['date'])
            
            st.line_chart(
                chart_data,
                x='date',
                y='failures',
                color='type' # Historical vs Forecast alag-alag color mein
            )
        else:
            st.warning("Could not plot forecast chart.")

    with col2:
        # --- RCA Insights (Goal 7) ---
        st.header("🏭 Top Failing Units (RCA)")
        
        rca_df = pd.DataFrame(analytics.get("top_failing_units", []))
        
        if not rca_df.empty:
            st.dataframe(rca_df, use_container_width=True)
        else:
            st.info("No failure data to display.")