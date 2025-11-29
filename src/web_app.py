import streamlit as st
import joblib
import numpy as np
import pandas as pd
import os

st.set_page_config(
    page_title="AI Crop Recommendation",
    page_icon="🌱",
    layout="centered"
)

# Load model + scaler + encoder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, '..', 'models', 'model.joblib')
SCALER_PATH = os.path.join(BASE_DIR, '..', 'models', 'scaler.joblib')
ENCODER_PATH = os.path.join(BASE_DIR, '..', 'models', 'label_encoder.joblib')

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
le = joblib.load(ENCODER_PATH)

# UI Styling
st.markdown("""
<style>
.result-card {
    padding: 20px;
    border-radius: 12px;
    background-color: #e9ffe9;
    border-left: 5px solid #2ecc71;
    margin-top: 20px;
    color: #000;
}
.sub-card {
    padding: 15px;
    background: #fff;
    border-radius: 10px;
    border: 1px solid #ccc;
    margin-top: 10px;
    color: #000;
}
</style>
""", unsafe_allow_html=True)

st.title("🌾 AI Crop Recommendation System")

col1, col2 = st.columns(2)

with col1:
    N = st.number_input("Nitrogen (N)", 0, 300, 50)
    P = st.number_input("Phosphorus (P)", 0, 300, 50)
    K = st.number_input("Potassium (K)", 0, 300, 50)

with col2:
    temperature = st.number_input("Temperature (°C)", -10, 60, 25)
    humidity = st.number_input("Humidity (%)", 0, 100, 60)
    ph = st.number_input("Soil pH", 0.0, 14.0, 6.5)
    rainfall = st.number_input("Rainfall (mm)", 0, 3000, 200)

if st.button("🌱 Recommend Crop"):
    features = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
    X = scaler.transform(features)

    probs = model.predict_proba(X)[0]
    top3_idx = probs.argsort()[-3:][::-1]
    top3_crops = le.inverse_transform(top3_idx)

    st.markdown("<div class='result-card'><h3>Top Recommended Crops:</h3></div>", unsafe_allow_html=True)

    for i in range(3):
        crop = top3_crops[i]
        conf = probs[top3_idx[i]] * 100

        st.markdown(f"""
        <div class='sub-card'>
            <b>Crop:</b> {crop}<br>
            <b>Match Confidence:</b> {conf:.2f}%
        </div>
        """, unsafe_allow_html=True)
