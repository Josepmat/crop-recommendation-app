from flask import Flask, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'model.joblib')
SCALER_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'scaler.joblib')
ENCODER_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'label_encoder.joblib')

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
le = joblib.load(ENCODER_PATH)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    features = [
        data["N"], data["P"], data["K"],
        data["temperature"], data["humidity"],
        data["ph"], data["rainfall"]
    ]

    X = scaler.transform([features])
    probs = model.predict_proba(X)[0]

    top3_idx = probs.argsort()[-3:][::-1]
    classes = le.inverse_transform(top3_idx)

    results = [
        {"crop": classes[i], "confidence": float(probs[top3_idx[i]])}
        for i in range(3)
    ]

    return jsonify({"top3": results})

@app.route("/")
def home():
    return "Crop API is running."

if __name__ == "__main__":
    app.run(port=5000, debug=True)
