"""
video_to_dataset.py
Ekstrak landmark tangan (MediaPipe) dari semua video dataset,
lalu simpan fitur ke dataset.csv untuk training.
"""

import cv2
import os
import csv
import mediapipe as mp

# ========================
# KONFIGURASI
# ========================
LABELS = ["berpikir", "berdoa", "pergi", "berapa", "duduk"]
BASE_FOLDER = "dataset_video"
OUTPUT_CSV = "dataset.csv"
MAX_FRAMES = 30          # ambil maks 30 frame per video
NUM_LANDMARKS = 21       # MediaPipe Hand: 21 titik
FEATURES_PER_FRAME = NUM_LANDMARKS * 2   # x, y per titik → 42 fitur/frame
TOTAL_FEATURES = MAX_FRAMES * FEATURES_PER_FRAME  # 1260 fitur total

# ========================
# MEDIAPIPE SETUP
# ========================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5
)


def extract_features_from_video(video_path):
    """
    Buka video, ambil MAX_FRAMES frame, ekstrak landmark tangan.
    Return list fitur flat [x0,y0,x1,y1,...] atau None jika gagal.
    """
    cap = cv2.VideoCapture(video_path)
    total_frames_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames_video == 0:
        cap.release()
        return None

    # Hitung indeks frame yang akan diambil (sampling merata)
    if total_frames_video <= MAX_FRAMES:
        indices = list(range(total_frames_video))
    else:
        step = total_frames_video / MAX_FRAMES
        indices = [int(i * step) for i in range(MAX_FRAMES)]

    all_frame_features = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            # Frame kosong → padding nol
            all_frame_features.extend([0.0] * FEATURES_PER_FRAME)
            continue

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(frame_rgb)

        if result.multi_hand_landmarks:
            lm = result.multi_hand_landmarks[0]
            frame_feats = []
            for point in lm.landmark:
                frame_feats.append(round(point.x, 6))
                frame_feats.append(round(point.y, 6))
        else:
            frame_feats = [0.0] * FEATURES_PER_FRAME

        all_frame_features.extend(frame_feats)

    cap.release()

    # Pastikan panjang fitur konsisten
    if len(all_frame_features) < TOTAL_FEATURES:
        all_frame_features += [0.0] * (TOTAL_FEATURES - len(all_frame_features))
    else:
        all_frame_features = all_frame_features[:TOTAL_FEATURES]

    return all_frame_features


def build_dataset():
    print("\n========================================")
    print("  EKSTRAK FITUR VIDEO → dataset.csv")
    print("========================================")

    header = ["label"] + [f"f{i}" for i in range(TOTAL_FEATURES)]

    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        total_written = 0
        for label in LABELS:
            label_folder = os.path.join(BASE_FOLDER, label)
            if not os.path.exists(label_folder):
                print(f"  [SKIP] Folder tidak ada: {label_folder}")
                continue

            videos = [v for v in os.listdir(label_folder) if v.endswith(".mp4")]
            if not videos:
                print(f"  [SKIP] Tidak ada video di: {label_folder}")
                continue

            label_count = 0
            for video_file in videos:
                video_path = os.path.join(label_folder, video_file)
                feats = extract_features_from_video(video_path)

                if feats is None:
                    print(f"  [ERROR] Gagal baca: {video_file}")
                    continue

                writer.writerow([label] + feats)
                label_count += 1
                total_written += 1
                print(f"  [OK] {label}/{video_file} → {len(feats)} fitur")

            print(f"  >>> {label}: {label_count} video diproses\n")

    print(f"========================================")
    print(f"  SELESAI! Total: {total_written} baris → {OUTPUT_CSV}")
    print(f"========================================\n")


if __name__ == "__main__":
    build_dataset()