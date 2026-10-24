
import cv2
import mediapipe as mp
import csv
import os

DATA_FILE = "hand_sign_dataset.csv"
FEATURE_COUNT = 63

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


def extract_features(landmarks, width, height):
    """
    Mengubah 21 landmark menjadi 63 fitur.
    Posisi relatif terhadap pergelangan tangan,
    lalu dinormalisasi berdasarkan lebar telapak.
    """

    points = []

    for point in landmarks:
        points.append([
            point.x * width,
            point.y * height,
            point.z * width,
        ])

    wrist = points[0]

    palm_width = (
        (points[5][0] - points[17][0]) ** 2
        + (points[5][1] - points[17][1]) ** 2
        + (points[5][2] - points[17][2]) ** 2
    ) ** 0.5

    if palm_width < 1:
        return None

    features = []

    for point in points:
        features.extend([
            (point[0] - wrist[0]) / palm_width,
            (point[1] - wrist[1]) / palm_width,
            (point[2] - wrist[2]) / palm_width,
        ])

    return features


def count_samples():
    counts = {"B": 0, "NOT_B": 0}

    if not os.path.exists(DATA_FILE):
        return counts

    with open(DATA_FILE, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            if row.get("label") in counts:
                counts[row["label"]] += 1

    return counts


def main():
    file_exists = os.path.exists(DATA_FILE)

    with open(DATA_FILE, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        if not file_exists or os.path.getsize(DATA_FILE) == 0:
            writer.writerow(
                ["label"] +
                [f"f{i}" for i in range(FEATURE_COUNT)]
            )

        camera = cv2.VideoCapture(0)

        if not camera.isOpened():
            print("Webcam tidak dapat dibuka.")
            return

        mode = None
        frame_count = 0
        saved_this_session = 0
        counts = count_samples()

        try:
            with mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                model_complexity=1,
                min_detection_confidence=0.6,
                min_tracking_confidence=0.6,
            ) as hands:

                print("=== SAFE SPACE: DATA COLLECTION ===")
                print("B = kumpulkan contoh huruf B SIBI")
                print("N = kumpulkan contoh selain B")
                print("P = jeda pengumpulan")
                print("Q = keluar")
                print("Data lama akan dipertahankan.")

                while True:
                    success, frame = camera.read()

                    if not success:
                        break

                    frame = cv2.flip(frame, 1)
                    height, width = frame.shape[:2]

                    rgb = cv2.cvtColor(
                        frame, cv2.COLOR_BGR2RGB
                    )

                    results = hands.process(rgb)

                    key = cv2.waitKey(1) & 0xFF

                    if key == ord("b"):
                        mode = "B"
                    elif key == ord("n"):
                        mode = "NOT_B"
                    elif key == ord("p"):
                        mode = None
                    elif key == ord("q"):
                        break

                    if results.multi_hand_landmarks:
                        for hand_landmarks in results.multi_hand_landmarks:
                            mp_draw.draw_landmarks(
                                frame,
                                hand_landmarks,
                                mp_hands.HAND_CONNECTIONS,
                            )

                    frame_count += 1

                    # Simpan setiap 15 frame ketika mode aktif.
                    if (
                        mode is not None
                        and results.multi_hand_landmarks
                        and frame_count % 15 == 0
                    ):
                        for hand_landmarks in results.multi_hand_landmarks:
                            features = extract_features(
                                hand_landmarks.landmark,
                                width,
                                height,
                            )

                            if features is not None:
                                writer.writerow([mode] + features)
                                counts[mode] += 1
                                saved_this_session += 1

                        file.flush()

                    mode_text = mode if mode else "PAUSED"
                    info = (
                        f"MODE: {mode_text} | "
                        f"B: {counts['B']} | "
                        f"NOT B: {counts['NOT_B']}"
                    )

                    cv2.putText(
                        frame,
                        info,
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.58,
                        (0, 255, 0),
                        2,
                    )

                    cv2.putText(
                        frame,
                        "B=collect B | N=collect NOT B | P=pause | Q=quit",
                        (10, height - 15),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (255, 255, 255),
                        1,
                    )

                    cv2.imshow(
                        "SAFE SPACE - Dataset Collection",
                        frame,
                    )

        finally:
            camera.release()
            cv2.destroyAllWindows()

    print("Pengumpulan selesai.")
    print("Sampel sesi ini:", saved_this_session)
    print("Total B:", counts["B"])
    print("Total NOT_B:", counts["NOT_B"])


if __name__ == "__main__":
    main()
