"""
training.py
Pipeline lengkap: ekstrak fitur dari video → training Random Forest → simpan model.
Compatible dengan mediapipe versi lama (< 0.10) dan baru (>= 0.10)
"""

import cv2
import os
import csv
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

# ========================
# IMPORT MEDIAPIPE (auto detect versi)
# ========================
try:
    import mediapipe as mp
    _ = mp.solutions.hands
    MP_NEW = False
    mp_hands_module = mp.solutions.hands
    HandsSolution = mp_hands_module.Hands
    print("[INFO] MediaPipe mode: versi lama (solutions API)")
except AttributeError:
    MP_NEW = True
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    import mediapipe as mp
    print("[INFO] MediaPipe mode: versi baru (Tasks API)")

# ========================
# KONFIGURASI
# ========================
LABELS = ["berpikir", "berdoa", "pergi", "berapa", "duduk"]
BASE_FOLDER = "dataset_video"
DATASET_CSV = "dataset.csv"
MODEL_OUTPUT = "rf_model.pkl"
ENCODER_OUTPUT = "label_encoder.pkl"

MAX_FRAMES = 30
NUM_LANDMARKS = 21
FEATURES_PER_FRAME = NUM_LANDMARKS * 2
TOTAL_FEATURES = MAX_FRAMES * FEATURES_PER_FRAME  # 1260

N_ESTIMATORS = 100
MAX_DEPTH = None
TEST_SIZE = 0.2
RANDOM_STATE = 42

# ========================
# INIT MEDIAPIPE HANDS
# ========================
if not MP_NEW:
    hands_detector = HandsSolution(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5
    )
else:
    MODEL_PATH_MP = "hand_landmarker.task"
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
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )
    hands_detector = mp_vision.HandLandmarker.create_from_options(options)


# ========================
# FUNGSI EKSTRAK LANDMARK
# ========================
def get_landmarks(frame_bgr):
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    if not MP_NEW:
        result = hands_detector.process(frame_rgb)
        if result.multi_hand_landmarks:
            lm = result.multi_hand_landmarks[0]
            feats = []
            for pt in lm.landmark:
                feats.append(round(pt.x, 6))
                feats.append(round(pt.y, 6))
            return feats
    else:
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = hands_detector.detect(mp_image)
        if result.hand_landmarks:
            lm = result.hand_landmarks[0]
            feats = []
            for pt in lm:
                feats.append(round(pt.x, 6))
                feats.append(round(pt.y, 6))
            return feats

    return [0.0] * FEATURES_PER_FRAME


# ================================================
# STEP 1: EKSTRAK FITUR VIDEO → CSV
# ================================================
def extract_features_from_video(video_path):
    cap = cv2.VideoCapture(video_path)
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_f == 0:
        cap.release()
        return None

    if total_f <= MAX_FRAMES:
        indices = list(range(total_f))
    else:
        step = total_f / MAX_FRAMES
        indices = [int(i * step) for i in range(MAX_FRAMES)]

    all_feats = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            all_feats.extend([0.0] * FEATURES_PER_FRAME)
            continue
        feats = get_landmarks(frame)
        all_feats.extend(feats)

    cap.release()

    if len(all_feats) < TOTAL_FEATURES:
        all_feats += [0.0] * (TOTAL_FEATURES - len(all_feats))
    else:
        all_feats = all_feats[:TOTAL_FEATURES]

    return all_feats


def build_csv():
    print("\n" + "=" * 45)
    print("  STEP 1: EKSTRAK FITUR VIDEO → CSV")
    print("=" * 45)

    header = ["label"] + [f"f{i}" for i in range(TOTAL_FEATURES)]
    total_rows = 0

    with open(DATASET_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for label in LABELS:
            folder = os.path.join(BASE_FOLDER, label)
            if not os.path.exists(folder):
                print(f"  [SKIP] Folder tidak ada: {folder}")
                continue

            videos = [v for v in os.listdir(folder) if v.endswith(".mp4")]
            if not videos:
                print(f"  [SKIP] Tidak ada .mp4 di: {folder}")
                continue

            count = 0
            for vf in videos:
                vpath = os.path.join(folder, vf)
                feats = extract_features_from_video(vpath)
                if feats is None:
                    print(f"  [ERROR] Gagal baca: {vf}")
                    continue
                writer.writerow([label] + feats)
                count += 1
                total_rows += 1

            print(f"  [OK] {label:15s} → {count} video diproses")

    print(f"\n  Total: {total_rows} baris → '{DATASET_CSV}'")
    return total_rows


# ================================================
# STEP 2: TRAINING RANDOM FOREST
# ================================================
def train_model():
    print("\n" + "=" * 45)
    print("  STEP 2: TRAINING RANDOM FOREST")
    print("=" * 45)

    if not os.path.exists(DATASET_CSV):
        print(f"  [ERROR] '{DATASET_CSV}' tidak ditemukan!")
        return False

    df = pd.read_csv(DATASET_CSV)
    print(f"  Dataset: {df.shape[0]} baris, {df.shape[1]} kolom")

    if df.shape[0] < 5:
        print("  [ERROR] Data terlalu sedikit (minimal 5 sampel)!")
        return False

    dist = df["label"].value_counts()
    print(f"\n  Distribusi label:")
    for lbl, cnt in dist.items():
        bar = "█" * cnt
        print(f"    {lbl:15s}: {cnt:3d}  {bar}")

    X = df.drop(columns=["label"]).values.astype(np.float32)
    y_raw = df["label"].values
    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    print(f"\n  Kelas: {list(le.classes_)}")
    print(f"  Fitur per sampel: {X.shape[1]}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"  Train: {len(X_train)} | Test: {len(X_test)}")

    print(f"\n  Training Random Forest ({N_ESTIMATORS} trees)...")
    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = (y_pred == y_test).mean()
    print(f"\n  Test Accuracy: {acc * 100:.2f}%")

    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=list(le.classes_)))

    with open(MODEL_OUTPUT, "wb") as f:
        pickle.dump(model, f)
    with open(ENCODER_OUTPUT, "wb") as f:
        pickle.dump(le, f)

    print(f"\n  [OK] Model disimpan: {MODEL_OUTPUT}")
    print(f"  [OK] Encoder disimpan: {ENCODER_OUTPUT}")
    return True


# ================================================
# MAIN
# ================================================
if __name__ == "__main__":
    print("\n" + "=" * 45)
    print("  TRAINING PIPELINE - BAHASA ISYARAT")
    print("=" * 45)

    if not os.path.exists(BASE_FOLDER):
        print(f"\n[ERROR] Folder '{BASE_FOLDER}' tidak ditemukan!")
        print("  Jalankan dulu: python collect_data.py")
        exit(1)

    total_video = 0
    for label in LABELS:
        folder = os.path.join(BASE_FOLDER, label)
        if os.path.exists(folder):
            total_video += len([f for f in os.listdir(folder) if f.endswith(".mp4")])

    if total_video == 0:
        print(f"\n[ERROR] Tidak ada video di '{BASE_FOLDER}'!")
        print("  Jalankan dulu: python collect_data.py")
        exit(1)

    print(f"\n  Ditemukan {total_video} video total.")

    rows = build_csv()
    if rows == 0:
        print("\n[ERROR] Tidak ada data berhasil diekstrak!")
        exit(1)

    success = train_model()

    if success:
        print("\n" + "=" * 45)
        print("  TRAINING SELESAI!")
        print("  Sekarang jalankan: python predict.py")
        print("=" * 45 + "\n")
    else:
        print("\n[ERROR] Training gagal.")