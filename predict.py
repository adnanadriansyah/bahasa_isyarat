"""
predict.py - Prediksi gesture real-time dari kamera
Compatible mediapipe versi lama dan baru (>= 0.10)
"""

import cv2
import pickle
import numpy as np
import collections
import time
import os

# ========================
# IMPORT MEDIAPIPE (auto detect versi)
# ========================
try:
    import mediapipe as mp
    _ = mp.solutions.hands
    MP_NEW = False
    mp_hands_module = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    mp_style = mp.solutions.drawing_styles
    print("[INFO] MediaPipe mode: versi lama")
except AttributeError:
    MP_NEW = True
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    import mediapipe as mp
    print("[INFO] MediaPipe mode: versi baru (Tasks API)")

# ========================
# KONFIGURASI
# ========================
MODEL_PATH      = "rf_model.pkl"
ENCODER_PATH    = "label_encoder.pkl"
MODEL_PATH_MP   = "hand_landmarker.task"

MAX_FRAMES          = 30
NUM_LANDMARKS       = 21
FEATURES_PER_FRAME  = NUM_LANDMARKS * 2
TOTAL_FEATURES      = MAX_FRAMES * FEATURES_PER_FRAME

CONFIDENCE_THRESHOLD = 0.40
SMOOTH_WINDOW        = 5

LABEL_COLORS = {
    "berpikir": (0, 200, 255),
    "berdoa":   (255, 150, 0),
    "pergi":    (0, 255, 120),
    "berapa":   (255, 50, 255),
    "duduk":    (50, 50, 255),
}

# ========================
# INIT MEDIAPIPE
# ========================
if not MP_NEW:
    hands_detector = mp_hands_module.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5
    )
else:
    if not os.path.exists(MODEL_PATH_MP):
        print("[INFO] Download MediaPipe hand landmarker model...")
        import urllib.request
        url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        urllib.request.urlretrieve(url, MODEL_PATH_MP)
        print(f"[OK] Model didownload: {MODEL_PATH_MP}")

    base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH_MP)
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        running_mode=mp_vision.RunningMode.VIDEO,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )
    hands_detector = mp_vision.HandLandmarker.create_from_options(options)


# ========================
# FUNGSI AMBIL LANDMARK
# ========================
def get_landmarks(frame_bgr, timestamp_ms=0):
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    hand_lm_draw = None  # untuk gambar di frame

    if not MP_NEW:
        result = hands_detector.process(frame_rgb)
        if result.multi_hand_landmarks:
            lm = result.multi_hand_landmarks[0]
            hand_lm_draw = lm
            feats = []
            for pt in lm.landmark:
                feats.append(pt.x)
                feats.append(pt.y)
            return feats, hand_lm_draw
    else:
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = hands_detector.detect_for_video(mp_image, timestamp_ms)
        if result.hand_landmarks:
            lm = result.hand_landmarks[0]
            feats = []
            for pt in lm:
                feats.append(pt.x)
                feats.append(pt.y)
            # Gambar landmark manual untuk versi baru
            hand_lm_draw = lm
            return feats, hand_lm_draw

    return [0.0] * FEATURES_PER_FRAME, None


def draw_landmarks_new(frame, landmarks):
    """Gambar landmark tangan untuk mediapipe versi baru."""
    if landmarks is None:
        return
    h, w = frame.shape[:2]
    points = []
    for pt in landmarks:
        cx, cy = int(pt.x * w), int(pt.y * h)
        points.append((cx, cy))
        cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)

    # Sambungkan jari-jari
    connections = [
        (0,1),(1,2),(2,3),(3,4),        # ibu jari
        (0,5),(5,6),(6,7),(7,8),         # telunjuk
        (0,9),(9,10),(10,11),(11,12),    # tengah
        (0,13),(13,14),(14,15),(15,16),  # manis
        (0,17),(17,18),(18,19),(19,20),  # kelingking
        (5,9),(9,13),(13,17),            # telapak
    ]
    for a, b in connections:
        if a < len(points) and b < len(points):
            cv2.line(frame, points[a], points[b], (0, 200, 100), 1)


# ========================
# HUD DISPLAY
# ========================
def draw_hud(frame, label, confidence, hand_detected):
    h, w = frame.shape[:2]
    color = LABEL_COLORS.get(label, (255, 255, 255))

    # Panel bawah
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 80), (w, h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    if label and confidence >= CONFIDENCE_THRESHOLD:
        label_display = label.upper().replace("_", " ")
        cv2.putText(frame, label_display, (20, h - 45),
                    cv2.FONT_HERSHEY_DUPLEX, 1.2, color, 2)
        # Bar confidence
        bar_w = int((w - 220) * confidence)
        cv2.rectangle(frame, (180, h - 38), (w - 20, h - 22), (60, 60, 60), -1)
        cv2.rectangle(frame, (180, h - 38), (180 + bar_w, h - 22), color, -1)
        cv2.putText(frame, f"{confidence*100:.0f}%", (w - 65, h - 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
    else:
        cv2.putText(frame, "Tunjukkan isyarat...", (20, h - 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (120, 120, 120), 2)

    # Judul kiri atas
    cv2.putText(frame, "BAHASA ISYARAT", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1)

    # Dot status tangan
    dot_color = (0, 255, 0) if hand_detected else (80, 80, 80)
    cv2.circle(frame, (w - 20, 20), 8, dot_color, -1)
    status_text = "Tangan OK" if hand_detected else "Tidak ada tangan"
    cv2.putText(frame, status_text, (w - 150, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 255, 0) if hand_detected else (80, 80, 80), 1)

    return frame


# ========================
# MAIN PREDICT
# ========================
def predict():
    print("\n========================================")
    print("  PREDIKSI REAL-TIME BAHASA ISYARAT")
    print("========================================")

    # Load model
    try:
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        with open(ENCODER_PATH, "rb") as f:
            le = pickle.load(f)
        print(f"[OK] Model loaded. Kelas: {list(le.classes_)}")
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        print("  Jalankan dulu: python training.py")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Kamera tidak ditemukan!")
        return

    frame_buffer      = collections.deque(maxlen=MAX_FRAMES)
    pred_history      = collections.deque(maxlen=SMOOTH_WINDOW)
    current_label     = ""
    current_conf      = 0.0
    last_print_time   = time.time()
    start_time        = time.time()

    print("[INFO] Kamera aktif. Tekan 'q' atau ESC untuk keluar.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        timestamp_ms = int((time.time() - start_time) * 1000)

        feats, hand_lm = get_landmarks(frame, timestamp_ms)
        frame_buffer.append(feats)
        hand_detected = hand_lm is not None

        # Gambar landmark
        if hand_lm is not None:
            if not MP_NEW:
                mp_draw.draw_landmarks(
                    frame, hand_lm,
                    mp_hands_module.HAND_CONNECTIONS,
                    mp_style.get_default_hand_landmarks_style(),
                    mp_style.get_default_hand_connections_style()
                )
            else:
                draw_landmarks_new(frame, hand_lm)

        # Prediksi saat buffer penuh
        if len(frame_buffer) == MAX_FRAMES:
            flat = [v for frame_feats in frame_buffer for v in frame_feats]
            X_input = np.array(flat, dtype=np.float32).reshape(1, -1)

            proba    = model.predict_proba(X_input)[0]
            pred_idx = np.argmax(proba)
            conf     = proba[pred_idx]
            label    = le.inverse_transform([pred_idx])[0]

            pred_history.append(label)

            if len(pred_history) == SMOOTH_WINDOW:
                vote     = collections.Counter(pred_history).most_common(1)[0][0]
                vote_ratio = collections.Counter(pred_history)[vote] / SMOOTH_WINDOW
                current_label = vote
                current_conf  = conf * vote_ratio

                if time.time() - last_print_time >= 1.0 and conf >= CONFIDENCE_THRESHOLD:
                    print(f"  >> {vote.upper().replace('_',' ')}  ({conf*100:.1f}%)")
                    last_print_time = time.time()

        frame = draw_hud(frame, current_label, current_conf, hand_detected)
        cv2.imshow("Prediksi Bahasa Isyarat  |  tekan Q untuk keluar", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\n[INFO] Selesai.")


if __name__ == "__main__":
    predict()