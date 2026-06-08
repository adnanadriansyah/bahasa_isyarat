"""
train.rf.py
Training model Random Forest dari dataset.csv hasil ekstraksi fitur video.
Model disimpan ke rf_model.pkl.
"""

import pandas as pd
import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

# ========================
# KONFIGURASI
# ========================
DATASET_CSV = "dataset.csv"
MODEL_OUTPUT = "rf_model.pkl"
ENCODER_OUTPUT = "label_encoder.pkl"
N_ESTIMATORS = 100
MAX_DEPTH = None
TEST_SIZE = 0.2
RANDOM_STATE = 42


def train():
    print("\n========================================")
    print("  TRAINING MODEL RANDOM FOREST - BAHASA ISYARAT")
    print("========================================")

    # --- Load dataset ---
    if not os.path.exists(DATASET_CSV):
        print(f"[ERROR] File '{DATASET_CSV}' tidak ditemukan!")
        print("  Jalankan dulu: python video_to_dataset.py")
        return

    df = pd.read_csv(DATASET_CSV)
    print(f"[INFO] Dataset loaded: {df.shape[0]} baris, {df.shape[1]} kolom")
    print(f"[INFO] Distribusi label:\n{df['label'].value_counts().to_string()}\n")

    if df.shape[0] < 5:
        print("[ERROR] Data terlalu sedikit untuk training!")
        return

    # --- Persiapan fitur dan label ---
    X = df.drop(columns=["label"]).values.astype(np.float32)
    y_raw = df["label"].values

    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    print(f"[INFO] Kelas terdeteksi: {list(le.classes_)}")
    print(f"[INFO] Jumlah fitur per sampel: {X.shape[1]}\n")

    # --- Split data ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"[INFO] Data train: {len(X_train)} | Data test: {len(X_test)}")

    # --- Training Random Forest ---
    print(f"\n[INFO] Training Random Forest ({N_ESTIMATORS} trees)...")
    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    # --- Evaluasi ---
    y_pred = model.predict(X_test)
    acc = (y_pred == y_test).mean()
    print(f"[HASIL] Test Accuracy: {acc * 100:.2f}%\n")

    # Feature importance
    importances = model.feature_importances_
    top_n = min(10, len(importances))
    top_idx = np.argsort(importances)[-top_n:][::-1]
    print(f"[INFO] Top {top_n} fitur terpenting (indeks): {top_idx}")
    print(f"[INFO] Skor importance: {[round(importances[i], 4) for i in top_idx]}\n")

    target_names = list(le.classes_)
    print("[INFO] Classification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names))

    print("[INFO] Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print("Labels:", target_names)
    print(cm)

    # --- Simpan model ---
    with open(MODEL_OUTPUT, "wb") as f:
        pickle.dump(model, f)
    with open(ENCODER_OUTPUT, "wb") as f:
        pickle.dump(le, f)

    print(f"\n[OK] Model disimpan: {MODEL_OUTPUT}")
    print(f"[OK] Label encoder disimpan: {ENCODER_OUTPUT}")
    print("========================================\n")


if __name__ == "__main__":
    train()