# frontend/app.py

import streamlit as st
import requests

# When deployed, change this to your Railway URL, e.g.:
# API_URL = "https://your-railway-app.up.railway.app"
API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="Diabetes Risk Insights (Educational)",
    page_icon="🩺",
    layout="centered"cd health-diabetes-ai/frontend
)

st.title("🩺 Diabetes Risk Insights (Educational Only)")
st.markdown(
    """
**Important:**  
This app is a **student project** for learning about AI & health data.  
It is **NOT** a medical device and **must not** be used for real diagnosis, treatment, or decisions.  
Always consult a qualified doctor for any health concerns.
"""
)

st.header("Enter your details")

col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=0, step=1)
    glucose = st.number_input("Glucose (mg/dL)", min_value=0.0, max_value=300.0, value=120.0)
    blood_pressure = st.number_input("Blood Pressure (mm Hg)", min_value=0.0, max_value=200.0, value=70.0)
    skin_thickness = st.number_input("Skin Thickness (mm)", min_value=0.0, max_value=99.0, value=20.0)

with col2:
    insulin = st.number_input("Insulin (IU/mL)", min_value=0.0, max_value=900.0, value=80.0)
    bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0)
    dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5)
    age = st.number_input("Age (years)", min_value=1, max_value=120, value=30)

if st.button("🔍 Estimate Learning-Only Risk"):
    with st.spinner("Contacting AI model..."):
        payload = {
            "Pregnancies": pregnancies,
            "Glucose": glucose,
            "BloodPressure": blood_pressure,
            "SkinThickness": skin_thickness,
            "Insulin": insulin,
            "BMI": bmi,
            "DiabetesPedigreeFunction": dpf,
            "Age": age
        }

        try:
            response = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
            if response.status_code == 200:
                data = response.json()
                st.subheader("Result (Educational Only)")
                st.write(f"**Risk label:** {data['risk_label']}")
                st.write(f"**Estimated probability (model):** {data['probability']:.2f}")
                st.info(data["explanation"])
            else:
                st.error(f"API returned status code {response.status_code}")
                st.text(response.text)
        except Exception as e:
            st.error("Could not reach the API. Check if the backend is running and URL is correct.")
            st.exception(e)

st.markdown("---")
st.caption("Created as a learning project using FastAPI, Streamlit and a diabetes dataset.")
