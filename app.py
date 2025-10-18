import streamlit as st
import requests
import os # YEH ADD KARO

# API ka base URL (hamara backend) - YEH LINE BADLO
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(layout="centered", page_title="Service Booking")

st.set_page_config(layout="centered", page_title="Service Booking")

def book_appointment(alert_id, vehicle_id, slot):
    """
    Backend API ko call karke slot book karta hai
    """
    try:
        response = requests.post(
            f"{API_BASE_URL}/book_slot",
            json={"alert_id": alert_id, "vehicle_id": vehicle_id, "slot": slot}
        )
        if response.status_code == 200:
            st.session_state['page'] = 'success' # Page badal do
            st.session_state['booked_slot'] = slot
            st.rerun() # Page ko refresh karo
        else:
            st.error(f"Error: {response.json().get('detail')}")
    except Exception as e:
        st.error(f"Could not connect to backend: {e}")

def show_booking_page(alert_id, vehicle_id):
    """
    Yeh main booking page dikhata hai
    """
    st.title("🔧 Service Booking")
    st.markdown(f"Your vehicle **{vehicle_id}** requires urgent maintenance.")
    st.info("Please select a service slot below.")

    # 1. Backend se available slots fetch karo
    try:
        slots_response = requests.get(f"{API_BASE_URL}/get_slots")
        if slots_response.status_code == 200:
            available_slots = slots_response.json().get("slots", [])
            
            if not available_slots:
                st.warning("No available slots found. Please check back later.")
                return
                
            # 2. Har slot ke liye ek button banao
            st.subheader("Available Slots")
            for slot in available_slots:
                if st.button(slot, key=slot, use_container_width=True):
                    # Button click hone par booking function call karo
                    book_appointment(alert_id, vehicle_id, slot)
        else:
            st.error("Could not fetch available slots from the server.")
    except requests.exceptions.ConnectionError:
        st.error("Failed to connect to the booking server (is main.py running?).")
    except Exception as e:
        st.error(f"An unknown error occurred: {e}")

def show_success_page():
    """
    Booking successful hone par yeh page dikhata hai
    """
    st.balloons()
    st.success(f"✅ Booking Confirmed!")
    st.markdown(f"Your service for **{st.session_state.get('vehicle_id')}** is confirmed for:")
    st.subheader(f"**{st.session_state.get('booked_slot')}**")
    st.markdown("---")
    st.markdown("You can now close this window.")

# --- Main App Logic ---

# Check karo ki URL mein parameters hain ya nahi
params = st.query_params

if 'page' not in st.session_state:
    st.session_state['page'] = 'booking'

if st.session_state['page'] == 'success':
    show_success_page()

# Agar URL mein alert_id hai, toh use state mein save karo
elif "alert_id" in params and "vehicle_id" in params:
    try:
        alert_id = int(params["alert_id"])
        vehicle_id = params["vehicle_id"]
        
        # State mein save karo taaki page refresh par gayab na ho
        st.session_state['alert_id'] = alert_id
        st.session_state['vehicle_id'] = vehicle_id
        
        show_booking_page(alert_id, vehicle_id)
        
    except ValueError:
        st.error("Invalid Alert ID in URL.")
        st.session_state['page'] = 'error'
else:
    # Agar koi URL se direct 8501 kholega
    st.title("Service Booking")
    st.error("Invalid link. Please use the link sent to your email.")
    st.session_state['page'] = 'error'