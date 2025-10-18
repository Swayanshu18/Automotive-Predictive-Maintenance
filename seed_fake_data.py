import sqlite3
import datetime
import random
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
DB_PATH = "main.db"

def seed_fake_alerts():
    """
    Inserts 30 fake historical alerts into the database for forecasting.
    """
    logging.info("Connecting to database to seed fake historical data...")
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        today = datetime.datetime.now()
        
        fake_alerts_to_create = 30
        
        logging.info(f"Inserting {fake_alerts_to_create} fake alerts for the past {fake_alerts_to_create} days...")
        
        for i in range(1, fake_alerts_to_create + 1):
            # Har din ke liye ek fake timestamp banao
            fake_date = today - datetime.timedelta(days=i)
            fake_date = fake_date.replace(hour=random.randint(9, 17), minute=random.randint(0, 59))
            
            # Ek fake alert data banao
            vehicle_id = f"Unit_{random.randint(2, 5)}" # Alag-alag units
            rul = round(random.uniform(1, 9), 2)
            status = random.choice(["Booked", "Notified"]) # Maan lo yeh process ho chuke hain
            timestamp_str = fake_date.strftime('%Y-%m-%d %H:%M:%S')

            # Database mein insert karo
            cursor.execute(
                """
                INSERT INTO alerts (vehicle_id, predicted_rul, timestamp, status)
                VALUES (?, ?, ?, ?)
                """,
                (vehicle_id, rul, timestamp_str, status)
            )
        
        conn.commit()
        conn.close()
        
        logging.info(f"SUCCESS: {fake_alerts_to_create} fake alerts were added to the database.")

    except Exception as e:
        logging.error(f"Failed to seed data: {e}")

if __name__ == "__main__":
    seed_fake_alerts()