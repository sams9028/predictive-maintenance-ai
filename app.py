import streamlit as st
import joblib
import numpy as np

# Load model
model = joblib.load("model.pkl")

st.title("🔧 AI Predictive Maintenance System")

st.write("Enter Machine Sensor Values:")

temperature = st.number_input("Temperature", value=70.0)
vibration = st.number_input("Vibration", value=5.0)
pressure = st.number_input("Pressure", value=30.0)

if st.button("Predict Failure"):
    input_data = np.array([[temperature, vibration, pressure]])
    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.error("⚠️ Machine Failure Likely!")
    else:
        st.success("✅ Machine is Operating Normally")
import time
import matplotlib.pyplot as plt

st.subheader("📡 Real-Time Sensor Simulation")

if st.button("Start Live Simulation"):

    placeholder = st.empty()

    for i in range(20):  # simulate 20 readings
        
        temp = np.random.normal(70, 10)
        vib = np.random.normal(5, 1.5)
        pres = np.random.normal(30, 5)

        prediction = model.predict([[temp, vib, pres]])

        with placeholder.container():
            st.write(f"Temperature: {temp:.2f}")
            st.write(f"Vibration: {vib:.2f}")
            st.write(f"Pressure: {pres:.2f}")

            if prediction[0] == 1:
                st.error("⚠️ Failure Predicted!")
            else:
                st.success("✅ Machine Operating Normally")

        time.sleep(1)
