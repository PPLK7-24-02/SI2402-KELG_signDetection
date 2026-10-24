
import cv2
import mediapipe as mp
import joblib
import math

from collections import deque

MODEL_FILE = "hand_sign_b_model.joblib"

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


def extract_features(landmarks, width, height):
    points = []

    for point in landmarks:
        points.append([
            point.x * width,
            point.y * height,
            point.z * width,
        ])

    wrist = points[0]

    palm_width = math.sqrt(
        (points[5][0] - points[17][0]) ** 2
        + (points[5][1] - points[17][1]) ** 2
        + (points[5][2] - points[17][2]) ** 2
    )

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


def main():
    try:
        model = joblib.load(MODEL_FILE)
    except FileNotFoundError:
        print("Model belum ditemukan.")
        print("Jalankan python train_model.py terlebih dahulu.")
        return

    if "B" not in model.classes_:
        print("Model tidak memiliki kelas B.")
        return

    b_index = list(model.classes_).index("B")

    # Riwayat prediksi untuk meredam perubahan sesaat.
    histories = {
        "Left": deque(maxlen=7),
        "Right": deque(maxlen=7),
        "Unknown": deque(maxlen=7),
    }

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Webcam tidak dapat dibuka.")
        return

    try:
        with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        ) as hands:

            print("SAFE SPACE - AI SIBI Letter B")
            print("Tekan Q pada jendela kamera untuk keluar.")

            while True:
                success, frame = camera.read()

                if not success:
                    print("Gagal membaca webcam.")
                    break

                frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]

                rgb = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )

                results = hands.process(rgb)
                visible_sides = set()

                if results.multi_hand_landmarks:
                    for i, hand_landmarks in enumerate(
                        results.multi_hand_landmarks
                    ):
                        mp_draw.draw_landmarks(
                            frame,
                            hand_landmarks,
                            mp_hands.HAND_CONNECTIONS,
                        )

                        side = "Unknown"

                        if results.multi_handedness:
                            side = (
                                results.multi_handedness[i]
                                .classification[0].label
                            )

                        if side not in histories:
                            side = "Unknown"

                        visible_sides.add(side)

                        features = extract_features(
                            hand_landmarks.landmark,
                            width,
                            height,
                        )

                        if features is None:
                            histories[side].clear()
                            continue

                        probabilities = model.predict_proba(
                            [features]
                        )[0]

                        b_score = float(probabilities[b_index])
                        histories[side].append(b_score)

                        average_score = sum(histories[side]) / len(
                            histories[side]
                        )

                        # Ambang awal untuk pengujian.
                        # Skor Random Forest belum tentu terkalibrasi.
                        if (
                            len(histories[side]) == 7
                            and average_score >= 0.80
                        ):
                            label = "LETTER B"
                            color = (0, 255, 0)
                        elif average_score <= 0.25:
                            label = "NOT B"
                            color = (0, 0, 255)
                        else:
                            label = "UNCERTAIN"
                            color = (0, 255, 255)

                        text = (
                            f"{side} | {label} | "
                            f"Model score: {average_score:.2f}"
                        )

                        cv2.putText(
                            frame,
                            text,
                            (10, 35 + i * 35),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.58,
                            color,
                            2,
                        )

                # Hapus riwayat tangan yang tidak lagi terlihat.
                for side in histories:
                    if side not in visible_sides:
                        histories[side].clear()

                if not visible_sides:
                    cv2.putText(
                        frame,
                        "NO HAND DETECTED",
                        (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2,
                    )

                cv2.imshow(
                    "SAFE SPACE - AI Letter B",
                    frame,
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("Program dihentikan.")


if __name__ == "__main__":
    main()
