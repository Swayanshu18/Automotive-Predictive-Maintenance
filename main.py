import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel
import uvicorn
import logging
import smtplib
from email.message import EmailMessage
from apscheduler.schedulers.background import BackgroundScheduler
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Boolean
from sqlalchemy.orm import sessionmaker, declarative_base, Session
from sqlalchemy.pool import StaticPool
import datetime
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tools.sm_exceptions import ValueWarning
import warnings

# --- 1. Setup (Logging) ---
logging.basicConfig(
    filename='server.log', 
    level=logging.INFO, 
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logging.getLogger('apscheduler').setLevel(logging.WARNING)

# --- 2. Database Setup (SQLite) ---
DATABASE_URL = "sqlite:///./main.db"
engine = create_engine(
    DATABASE_URL, 
    connect_args={"check_same_thread": False},
    poolclass=StaticPool
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# --- Database Models ---
class Alert(Base):
    __tablename__ = "alerts"
    id = Column(Integer, primary_key=True, index=True)
    vehicle_id = Column(String, default="Unit_1")
    predicted_rul = Column(Float)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    status = Column(String, default="Pending") # Pending -> Notified -> Booked

# !! NEW TABLE FOR GOAL 5 !!
class Booking(Base):
    __tablename__ = "bookings"
    id = Column(Integer, primary_key=True, index=True)
    alert_id = Column(Integer)
    vehicle_id = Column(String)
    booking_slot = Column(String)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    status = Column(String, default="Confirmed") # Confirmed -> Completed

# Database aur Tables banayein
Base.metadata.create_all(bind=engine)

# Dependency (Database session ke liye)
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# --- 3. Load ML Model (Diagnosis Agent) ---
try:
    model = joblib.load('failure_model.pkl')
    logging.info("[DiagnosisAgent] Model 'failure_model.pkl' loaded successfully.")
except FileNotFoundError:
    model = None
    logging.error("[DiagnosisAgent] 'failure_model.pkl' not found! Train the model first.")

# --- 4. Pydantic Input/Output Models ---
class SensorData(BaseModel):
    sensor_1: float; sensor_2: float; sensor_3: float; sensor_4: float
    sensor_5: float; sensor_6: float; sensor_7: float; sensor_8: float
    sensor_9: float; sensor_10: float; sensor_11: float; sensor_12: float
    sensor_13: float; sensor_14: float; sensor_15: float; sensor_16: float
    sensor_17: float; sensor_18: float; sensor_19: float

# !! NEW MODEL FOR GOAL 5 !!
class BookingRequest(BaseModel):
    alert_id: int
    vehicle_id: str
    slot: str

# --- 5. Phase 2: Agents (Master & Email) ---

# Customer Engagement Agent (Goal 3)
def send_alert_email(alert_id, vehicle_id, rul):
    SENDER_EMAIL = "22it3057@rgipt.ac.in"
    SENDER_PASSWORD = "cjwa ajdq jhrv dzxe" 
    RECEIVER_EMAIL = "swayanshu1808@gmail.cm"

    body = f"""
    URGENT: Predictive Maintenance Alert
    --------------------------------------
    Vehicle ID: {vehicle_id}
    Predicted Failure (RUL): {rul:.2f} days
    
    Service is required immediately.
    
    Click here to book a service slot:
    http://localhost:8501?alert_id={alert_id}&vehicle_id={vehicle_id}
    """
    
    msg = EmailMessage()
    msg.set_content(body)
    msg['Subject'] = f'URGENT: Maintenance Alert for Vehicle {vehicle_id}'
    msg['From'] = SENDER_EMAIL
    msg['To'] = RECEIVER_EMAIL

    try:
        logging.info(f"[EmailAgent] Sending alert email for {vehicle_id}...")
        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(SENDER_EMAIL, SENDER_PASSWORD)
        server.send_message(msg)
        server.quit()
        logging.info(f"[EmailAgent] Email sent successfully for Alert ID {alert_id}.")
        return True
    except Exception as e:
        logging.error(f"[EmailAgent] Failed to send email: {e}")
        return False

# Master Agent (Orchestrator Logic)
def check_for_alerts():
    db = SessionLocal() # Ek naya session banao
    try:
        pending_alerts = db.query(Alert).filter(Alert.status == "Pending").all()
        
        if not pending_alerts:
            return

        logging.info(f"[MasterAgent] Found {len(pending_alerts)} pending alerts. Processing...")
        
        for alert in pending_alerts:
            success = send_alert_email(
                alert_id=alert.id, 
                vehicle_id=alert.vehicle_id, 
                rul=alert.predicted_rul
            )
            
            if success:
                alert.status = "Notified"
                db.commit()
                logging.info(f"[MasterAgent] Alert {alert.id} status updated to 'Notified'.")
            else:
                logging.error(f"[MasterAgent] Failed to process Alert {alert.id}.")
                
    finally:
        db.close()

# --- 6. FastAPI App & Endpoints ---
app = FastAPI(
    title="Predictive Maintenance API",
    description="Simulates real-time failure prediction with alerting and booking"
)

@app.on_event("startup")
def startup_event():
    scheduler = BackgroundScheduler(daemon=True)
    scheduler.add_job(check_for_alerts, 'interval', seconds=30)
    scheduler.start()
    logging.info("[MasterAgent] Started. Checking for alerts every 30 seconds.")

@app.get("/")
def read_root():
    return {"message": "Predictive Maintenance API (v3) is running."}

# Data Ingestion (Goal 1 & 2)
@app.post("/ingest/")
def ingest_data_and_predict(data: SensorData, db: Session = Depends(get_db)):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded.")

    logging.info(f"[DataAnalysisAgent] Received data for Unit_1")
    
    input_df = pd.DataFrame([data.model_dump()])
    features = [f'sensor_{i}' for i in range(1, 20)]
    input_data = input_df[features]

    predicted_rul = model.predict(input_data)[0]
    alert = False

    if predicted_rul < 40: 
        alert = True
        logging.warning(f"[DiagnosisAgent] ALERT! Predicted RUL is {predicted_rul:.2f}.")
        
        exists = db.query(Alert).filter(
            Alert.vehicle_id == "Unit_1", 
            Alert.status.in_(["Pending", "Notified", "Booked"]) # Booked bhi check karo
        ).first()
        
        if not exists:
            new_alert = Alert(
                vehicle_id="Unit_1",
                predicted_rul=predicted_rul,
                status="Pending" 
            )
            db.add(new_alert)
            db.commit()
            logging.info(f"[DataAnalysisAgent] New alert saved to DB for Unit_1.")
    
    return {
        "predicted_rul": round(predicted_rul, 2),
        "alert_triggered": alert
    }
# for dashboard for garage owner
@app.get("/analytics-report")
def get_analytics_report(db: Session = Depends(get_db)):
    """
    RCA/CAPA Agent: Yeh Business Dashboard ke liye analytics data return karta hai.
    """
    logging.info("[AnalyticsAgent] Generating report for dashboard...")
    try:
        alerts_df = pd.read_sql_query("SELECT * FROM alerts", con=db.bind)
        bookings_df = pd.read_sql_query("SELECT * FROM bookings", con=db.bind)
        
        if alerts_df.empty:
            raise HTTPException(status_code=404, detail="No alert data found to generate report.")

        total_alerts = len(alerts_df)
        total_booked = alerts_df[alerts_df['status'] == 'Booked'].shape[0]
        booking_rate = (total_booked / total_alerts) * 100 if total_alerts > 0 else 0
        
        top_failing_units = alerts_df['vehicle_id'].value_counts().reset_index()
        top_failing_units.columns = ['vehicle_id', 'failure_count']

        return {
            "total_alerts": total_alerts,
            "total_booked": total_booked,
            "booking_rate": round(booking_rate, 2),
            "top_failing_units": top_failing_units.to_dict('records') # JSON ke liye
        }
    except Exception as e:
        logging.error(f"[AnalyticsAgent] Failed to generate report: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# --- !! NEW ENDPOINT FOR FORECAST (GOAL 4) !! ---
@app.get("/demand-forecast")
def get_demand_forecast(db: Session = Depends(get_db)):
    """
    Demand Forecast Agent: Yeh Business Dashboard ke liye forecast data return karta hai.
    """
    logging.info("[ForecastAgent] Generating forecast for dashboard...")
    try:
        alerts_df = pd.read_sql_query("SELECT timestamp FROM alerts", con=db.bind)
        
        if alerts_df.empty or len(alerts_df) < 5:
            raise HTTPException(status_code=404, detail=f"Not enough data ({len(alerts_df)} alerts) to forecast.")

        alerts_df['timestamp'] = pd.to_datetime(alerts_df['timestamp'], format='mixed')
        daily_demand = alerts_df.set_index('timestamp').resample('D').size().rename('failures')
        daily_demand = daily_demand.asfreq('D', fill_value=0)
        
        if len(daily_demand) < 5:
             raise HTTPException(status_code=404, detail="Not enough daily data points to forecast.")

        model = ARIMA(daily_demand, order=(1, 1, 0))
        model_fit = model.fit()
        forecast = model_fit.forecast(steps=7) # Agle 7 din ka forecast
        
        # Data ko JSON-friendly format mein convert karo
        historical_df = daily_demand.reset_index()
        historical_df.columns = ['date', 'failures']
        
        forecast_df = forecast.reset_index()
        forecast_df.columns = ['date', 'predicted_failures']
        forecast_df['predicted_failures'] = forecast_df['predicted_failures'].apply(lambda x: round(x, 0))

        return {
            "historical_data": historical_df.to_dict('records'),
            "forecast_data": forecast_df.to_dict('records')
        }
    except Exception as e:
        logging.error(f"[ForecastAgent] Failed to generate forecast: {e}")
        raise HTTPException(status_code=500, detail=str(e))
# --- !! NEW ENDPOINTS FOR GOAL 5 !! ---

@app.get("/get_slots")
def get_available_slots():
    """
    Scheduling Agent: Yeh available slots return karta hai.
    (Abhi ke liye yeh dummy data hai)
    """
    logging.info("[SchedulingAgent] Fetching available slots...")
    # Real project mein, yeh service center ke database se aayega
    return {
        "slots": [
            "Today - 10:00 AM",
            "Today - 02:00 PM",
            "Tomorrow - 09:00 AM",
            "Tomorrow - 11:00 AM"
        ]
    }

@app.post("/book_slot")
def book_service_slot(request: BookingRequest, db: Session = Depends(get_db)):
    """
    Scheduling Agent: Yeh booking ko confirm karta hai.
    """
    logging.info(f"[SchedulingAgent] Received booking request for Alert ID {request.alert_id}")
    
    # 1. Alert ko dhoondo
    alert = db.query(Alert).filter(Alert.id == request.alert_id).first()
    
    if not alert:
        logging.error(f"[SchedulingAgent] Booking failed. Alert ID {request.alert_id} not found.")
        raise HTTPException(status_code=404, detail="Alert ID not found.")
        
    if alert.status == "Booked":
        logging.warning(f"[SchedulingAgent] Booking failed. Alert {request.alert_id} is already booked.")
        raise HTTPException(status_code=400, detail="This alert is already booked.")

    # 2. Nayi booking create karo
    new_booking = Booking(
        alert_id=request.alert_id,
        vehicle_id=request.vehicle_id,
        booking_slot=request.slot
    )
    db.add(new_booking)
    
    # 3. Alert ka status 'Booked' update karo
    alert.status = "Booked"
    
    db.commit()
    
    logging.info(f"[SchedulingAgent] SUCCESS! Booking confirmed for Alert {request.alert_id} at {request.slot}")
    
    # (Goal 6: Yahaan aap customer ko confirmation email bhej sakte hain)
    
    return {
        "message": "Booking confirmed successfully!",
        "booking_id": new_booking.id,
        "slot": new_booking.booking_slot
    }

# --- 7. Server Run ---
if __name__ == "__main__":
    print("Starting FastAPI server (v3 with Booking) at http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)