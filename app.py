import os
import pickle
import numpy as np
import collections
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

MODEL_PATH = "rf_model.pkl"
ENCODER_PATH = "label_encoder.pkl"

MAX_FRAMES = 30
NUM_LANDMARKS = 21
FEATURES_PER_FRAME = NUM_LANDMARKS * 2
TOTAL_FEATURES = MAX_FRAMES * FEATURES_PER_FRAME

CONFIDENCE_THRESHOLD = 0.30
SMOOTH_WINDOW = 5

model = None
label_encoder = None

gesture_info = {
    "berpikir": {
        "emoji": "🤔",
        "description": "Berpikir / Thinking",
        "color": "#00c8ff",
    },
    "berdoa": {
        "emoji": "🙏",
        "description": "Berdoa / Praying",
        "color": "#ff9600",
    },
    "pergi": {
        "emoji": "🚶",
        "description": "Pergi / Going",
        "color": "#00ff78",
    },
    "berapa": {
        "emoji": "❓",
        "description": "Berapa / How Many",
        "color": "#ff32ff",
    },
    "duduk": {
        "emoji": "🪑",
        "description": "Duduk / Sit",
        "color": "#3232ff",
    },
}

def load_models():
    global model, label_encoder
    try:
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        with open(ENCODER_PATH, "rb") as f:
            label_encoder = pickle.load(f)
        print(f"[OK] Model loaded. Classes: {list(label_encoder.classes_)}")
        return True
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        print("  Run training.py first!")
        return False

def predict_from_landmarks(landmarks_buffer):
    if len(landmarks_buffer) < MAX_FRAMES:
        return None, 0.0
    flat = [v for frame in landmarks_buffer for v in frame]
    X_input = np.array(flat, dtype=np.float32).reshape(1, -1)
    proba = model.predict_proba(X_input)[0]
    pred_idx = np.argmax(proba)
    conf = float(proba[pred_idx])
    label = label_encoder.inverse_transform([pred_idx])[0]
    return label, conf


@app.route("/")
def index():
    return render_template("index.html", gestures=gesture_info)


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json()
    if not data or "landmarks" not in data:
        return jsonify({"error": "No landmarks data"}), 400
    landmarks = data["landmarks"]
    if len(landmarks) < MAX_FRAMES:
        return jsonify({
            "prediction": None,
            "confidence": 0.0,
            "progress": len(landmarks) / MAX_FRAMES,
            "message": f"Collecting frames... {len(landmarks)}/{MAX_FRAMES}"
        })
    label, conf = predict_from_landmarks(landmarks[-MAX_FRAMES:])
    info = gesture_info.get(label, {})
    return jsonify({
        "prediction": label,
        "confidence": round(conf, 4),
        "emoji": info.get("emoji", ""),
        "description": info.get("description", label),
        "color": info.get("color", "#ffffff"),
        "progress": 1.0,
        "message": ""
    })


if __name__ == "__main__":
    if load_models():
        app.run(debug=True, host="0.0.0.0", port=5000)
    else:
        print("[ERROR] Failed to load models. Exiting.")
