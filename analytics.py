import pandas as pd
import sqlite3
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

DB_PATH = "main.db"

def generate_rca_report():
    """
    (Goal 7) Generates a Root Cause Analysis (RCA) and Corrective Action (CAPA) report.
    """
    logging.info("[AnalyticsAgent] Connecting to database...")
    try:
        conn = sqlite3.connect(DB_PATH)
        
        # 'Alerts' table se saara failure data load karo
        alerts_df = pd.read_sql_query("SELECT * FROM alerts", conn)
        
        # 'Bookings' table se booking data load karo
        bookings_df = pd.read_sql_query("SELECT * FROM bookings", conn)
        
        conn.close()
        
        if alerts_df.empty:
            logging.warning("[AnalyticsAgent] No alerts found in database. Report is empty.")
            return

        logging.info(f"[AnalyticsAgent] Analyzing {len(alerts_df)} alerts and {len(bookings_df)} bookings...")

        # --- Analysis Logic ---
        # Abhi hamare paas sirf 'vehicle_id' hai, hum usi par group karenge
        # Real project mein, yahaan 'component_name' ya 'failure_code' hota
        
        total_alerts = len(alerts_df)
        total_booked = alerts_df[alerts_df['status'] == 'Booked'].shape[0]
        booking_rate = (total_booked / total_alerts) * 100 if total_alerts > 0 else 0
        
        # Sabse zyaada fail hone waale units
        top_failing_units = alerts_df['vehicle_id'].value_counts().head(5)

        # --- Report Generation ---
        report = f"""
        =================================================
             Predictive Maintenance Analytics Report
                    (RCA/CAPA Insights)
        =================================================
        
        Generated On: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
        
        --- Executive Summary ---
        Total Alerts Generated: {total_alerts}
        Total Services Booked:  {total_booked}
        Customer Booking Rate:  {booking_rate:.2f}%
        
        --- Manufacturing Insights (RCA) ---
        (Goal 7: Identifies recurring problems)
        
        Top Failing Vehicle/Unit IDs:
        ---------------------------------
        {top_failing_units.to_string()}
        
        
        --- Corrective Actions (CAPA) ---
        * Action: Investigate 'Unit_1' (aur baaki top units) for potential 
                  recurring hardware faults.
        * Action: Customer booking rate is {booking_rate:.2f}%. 
                  Analyze 'Notified' alerts to improve booking conversion.
                  
        =================================================
        End of Report
        """
        
        print(report)
        
        # Report ko file mein save karo
        with open("analytics_report.txt", "w") as f:
            f.write(report)
            
        logging.info("[AnalyticsAgent] 'analytics_report.txt' generated successfully.")

    except Exception as e:
        logging.error(f"[AnalyticsAgent] Failed to generate report: {e}")

if __name__ == "__main__":
    generate_rca_report()