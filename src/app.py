import streamlit as st
import requests
import pandas as pd

st.set_page_config(
    page_title="AI Crop Recommendation",
    page_icon="🌱",
    layout="centered",
)

st.markdown("""
<style>

.big-font {
    font-size:26px !important;
    font-weight:700 !important;
    color:#000000 !important;
}

.result-card {
    padding: 20px;
    border-radius: 15px;
    background-color: #e9ffe9; 
    border-left: 5px solid #2ecc71;
    margin-top: 15px;
    color:#000000 !important;
}

.sub-card {
    padding: 15px;
    border-radius: 10px;
    background-color: #ffffff;
    border: 1px solid #cccccc;
    margin-top: 10px;
    color:#000000 !important;
    font-size: 18px;
}

</style>
""", unsafe_allow_html=True)


st.title("🌾 AI Crop Recommendation System")
st.write("### Enter the environmental & soil parameters below:")

col1, col2 = st.columns(2)

with col1:
    N = st.number_input("Nitrogen (N)", 0, 500, 50)
    P = st.number_input("Phosphorus (P)", 0, 500, 50)
    K = st.number_input("Potassium (K)", 0, 500, 50)

with col2:
    temperature = st.number_input("Temperature (°C)", -10, 60, 25)
    humidity = st.number_input("Humidity (%)", 0, 100, 60)
    ph = st.number_input("Soil pH", 0.0, 14.0, 6.5)
    rainfall = st.number_input("Rainfall (mm)", 0, 500, 200)

if st.button("🌱 Recommend Crop", use_container_width=True):
    url = "http://127.0.0.1:5000/predict"

    payload = {
        "N": N, "P": P, "K": K,
        "temperature": temperature,
        "humidity": humidity,
        "ph": ph,
        "rainfall": rainfall
    }

    response = requests.post(url, json=payload)

    if response.status_code == 200:
        result = response.json()["top3"]

        st.markdown("<div class='result-card big-font'>Top Recommended Crops:</div>", unsafe_allow_html=True)

        for item in result:
            st.markdown(
                f"""
                <div class='sub-card'>
                    <b>Crop:</b> {item['crop']} <br>
                    <b>Match Confidence:</b> {round(item['confidence']*100, 2)}%
                </div>
                """, 
                unsafe_allow_html=True
            )
    else:
        st.error("⚠️ Error connecting to API")
