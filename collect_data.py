"""
collect_data.py
Otomatis collect dataset video untuk setiap gesture/label.
Tekan 's' untuk mulai rekam, 'q' untuk skip ke gesture berikutnya.
"""

import cv2
import os
import time

# ========================
# KONFIGURASI
# ========================
LABELS = ["berpikir", "berdoa", "pergi", "berapa", "duduk"]
VIDEOS_PER_LABEL = 10        # jumlah video per gesture
VIDEO_DURATION_SEC = 2       # durasi tiap video (detik)
FPS = 20                     # frame per second
BASE_FOLDER = "dataset_video"
COUNTDOWN_SEC = 3            # hitung mundur sebelum rekam

# ========================
# FUNGSI UTAMA
# ========================

def get_video_count(folder):
    if not os.path.exists(folder):
        return 0
    return len([f for f in os.listdir(folder) if f.endswith(".mp4")])


def countdown(cap, window_name, label, count_from=3):
    """Tampilkan hitung mundur di layar."""
    for i in range(count_from, 0, -1):
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        # overlay gelap
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)

        cv2.putText(frame, f"Gesture: {label}", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        cv2.putText(frame, f"Mulai dalam: {i}", (w // 2 - 120, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 255, 0), 4)
        cv2.imshow(window_name, frame)
        cv2.waitKey(1000)


def record_video(cap, save_path, duration_sec, fps, label, video_num, total):
    """Rekam dan simpan satu video."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    ret, sample = cap.read()
    if not ret:
        print("Kamera tidak bisa dibaca!")
        return False
    h, w = sample.shape[:2]

    out = cv2.VideoWriter(save_path, fourcc, fps, (w, h))
    total_frames = int(duration_sec * fps)
    frame_count = 0
    start = time.time()

    while frame_count < total_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        out.write(frame)

        # HUD
        elapsed = time.time() - start
        remaining = max(0, duration_sec - elapsed)
        progress = int((frame_count / total_frames) * w)

        display = frame.copy()
        cv2.rectangle(display, (0, h - 10), (progress, h), (0, 255, 0), -1)
        cv2.putText(display, f"REKAM  {label}  [{video_num}/{total}]", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        cv2.putText(display, f"Sisa: {remaining:.1f}s", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.imshow("Collect Data", display)
        cv2.waitKey(1)
        frame_count += 1

    out.release()
    return True


def collect_all():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Kamera tidak ditemukan!")
        return

    cap.set(cv2.CAP_PROP_FPS, FPS)
    WIN = "Collect Data"
    cv2.namedWindow(WIN)

    print("\n========================================")
    print("  AUTO COLLECT DATASET BAHASA ISYARAT")
    print("========================================")
    print(f"  Gesture  : {LABELS}")
    print(f"  Per label: {VIDEOS_PER_LABEL} video")
    print(f"  Durasi   : {VIDEO_DURATION_SEC} detik/video")
    print("  Tekan 's' untuk mulai rekam")
    print("  Tekan 'q' untuk skip gesture ini")
    print("  Tekan 'ESC' untuk keluar")
    print("========================================\n")

    for label in LABELS:
        label_folder = os.path.join(BASE_FOLDER, label)
        os.makedirs(label_folder, exist_ok=True)

        start_count = get_video_count(label_folder)
        target = start_count + VIDEOS_PER_LABEL
        video_num = start_count + 1

        print(f"\n>>> GESTURE: {label.upper()} ({start_count} video sudah ada, target +{VIDEOS_PER_LABEL})")

        # Layar instruksi tunggu
        skip_label = False
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)

            cv2.putText(frame, f"GESTURE: {label}", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
            cv2.putText(frame, f"Target: {VIDEOS_PER_LABEL} video ({VIDEO_DURATION_SEC}s/video)", (20, 95),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 200, 200), 2)
            cv2.putText(frame, "Tekan 's' = Mulai Rekam", (20, h - 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, "Tekan 'q' = Skip  |  ESC = Keluar", (20, h - 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 255), 2)
            cv2.imshow(WIN, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('s'):
                break
            elif key == ord('q'):
                skip_label = True
                print(f"  [SKIP] Gesture {label} dilewati.")
                break
            elif key == 27:  # ESC
                print("\nDihentikan oleh pengguna.")
                cap.release()
                cv2.destroyAllWindows()
                return

        if skip_label:
            continue

        # Rekam semua video untuk label ini
        for i in range(VIDEOS_PER_LABEL):
            video_name = f"{label}_{video_num}.mp4"
            save_path = os.path.join(label_folder, video_name)

            countdown(cap, WIN, label, COUNTDOWN_SEC)
            success = record_video(cap, save_path, VIDEO_DURATION_SEC, FPS,
                                   label, i + 1, VIDEOS_PER_LABEL)

            if success:
                print(f"  [OK] Disimpan: {save_path}")
                video_num += 1
            else:
                print(f"  [ERROR] Gagal menyimpan video ke-{i+1}")

            # Jeda sebentar antar rekaman
            time.sleep(0.5)

            # Cek ESC di antara rekaman
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                print("\nDihentikan di tengah.")
                cap.release()
                cv2.destroyAllWindows()
                return

        print(f"  [SELESAI] {VIDEOS_PER_LABEL} video untuk '{label}' berhasil direkam!")

    cap.release()
    cv2.destroyAllWindows()
    print("\n========================================")
    print("  SEMUA GESTURE SELESAI DIREKAM!")
    print("========================================\n")


if __name__ == "__main__":
    collect_all()