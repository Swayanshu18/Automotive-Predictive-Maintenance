import sqlite3
import pandas as pd
import datetime
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
DB_PATH = "main.db"

def backdate_alerts():
    logging.info("Connecting to database to backdate data...")
    try:
        conn = sqlite3.connect(DB_PATH)
        # Load alerts into pandas
        alerts_df = pd.read_sql_query("SELECT id, timestamp FROM alerts", conn)
        
        if alerts_df.empty:
            logging.warning("No alerts found in database. Run simulator.py first.")
            conn.close()
            return

        logging.info(f"Found {len(alerts_df)} alerts. Spreading them over the last 30 days...")

        # Create a list of new dates
        today = datetime.datetime.now()
        new_dates = []
        
        for i in range(len(alerts_df)):
            # Har alert ko 'i' din peeche bhej do (max 30 din)
            days_to_subtract = i % 30 
            new_date = today - datetime.timedelta(days=days_to_subtract)
            # Thoda random time add karo
            new_date = new_date.replace(hour=i % 23, minute=i % 59)
            new_dates.append(new_date.strftime('%Y-%m-%d %H:%M:%S'))

        # Data ko reverse karo taaki puraane alerts ka date purana ho
        alerts_df['new_timestamp'] = new_dates[::-1]
        
        # Database update karo
        cursor = conn.cursor()
        for index, row in alerts_df.iterrows():
            cursor.execute(
                "UPDATE alerts SET timestamp = ? WHERE id = ?", 
                (row['new_timestamp'], int(row['id']))
            )
        
        conn.commit()
        conn.close()
        
        logging.info(f"SUCCESS: {len(alerts_df)} alerts have been backdated.")

    except Exception as e:
        logging.error(f"Failed to backdate data: {e}")

if __name__ == "__main__":
    backdate_alerts()