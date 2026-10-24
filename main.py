
from anti_spam import CameraAntiSpam

import cv2
import mediapipe as mp
import math


# ==========================================
# KONFIGURASI SAFE SPACE
# ==========================================

CAMERA_ID = "CCTV-A1"

STABLE_SECONDS = 2.0
COOLDOWN_SECONDS = 30.0
RESET_SECONDS = 1.0

REQUIRED_FRAMES = 5

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# Anti-spam untuk kamera ini.
# Buat satu kali, jangan di dalam loop webcam.
anti_spam = CameraAntiSpam(
    stable_seconds=STABLE_SECONDS,
    cooldown_seconds=COOLDOWN_SECONDS,
    reset_seconds=RESET_SECONDS,
)


# ==========================================
# FUNGSI GEOMETRI TANGAN
# ==========================================

def distance(a, b):
    return math.sqrt(
        (a.x - b.x) ** 2
        + (a.y - b.y) ** 2
        + (a.z - b.z) ** 2
    )


def angle(a, b, c):
    ba = (
        a.x - b.x,
        a.y - b.y,
        a.z - b.z
    )

    bc = (
        c.x - b.x,
        c.y - b.y,
        c.z - b.z
    )

    dot = sum(x * y for x, y in zip(ba, bc))

    len_ba = math.sqrt(sum(x * x for x in ba))
    len_bc = math.sqrt(sum(x * x for x in bc))

    if len_ba == 0 or len_bc == 0:
        return 0

    cosine = dot / (len_ba * len_bc)
    cosine = max(-1, min(1, cosine))

    return math.degrees(math.acos(cosine))


# ==========================================
# DETEKSI HEURISTIK HURUF B
# ==========================================

def detect_letter_b(points):
    """
    Heuristik awal untuk bentuk tangan huruf B.
    Belum merupakan model klasifikasi SIBI
    yang dilatih khusus.
    """

    fingers = [
        (5, 6, 7, 8),
        (9, 10, 11, 12),
        (13, 14, 15, 16),
        (17, 18, 19, 20),
    ]

    wrist = points[0]
    extended_count = 0

    for mcp, pip, dip, tip in fingers:
        pip_angle = angle(
            points[mcp],
            points[pip],
            points[dip]
        )

        dip_angle = angle(
            points[pip],
            points[dip],
            points[tip]
        )

        tip_farther = (
            distance(points[tip], wrist)
            > distance(points[pip], wrist)
        )

        if (
            pip_angle > 145
            and dip_angle > 145
            and tip_farther
        ):
            extended_count += 1

    # Empat jari harus tampak lurus.
    if extended_count != 4:
        return False

    # Perkiraan ibu jari terlipat dekat telapak.
    thumb_tip = points[4]
    index_mcp = points[5]
    middle_mcp = points[9]
    pinky_mcp = points[17]

    palm_width = distance(index_mcp, pinky_mcp)

    if palm_width < 0.001:
        return False

    thumb_folded = (
        distance(thumb_tip, index_mcp) < palm_width * 0.8
        or distance(thumb_tip, middle_mcp) < palm_width * 0.8
    )

    if not thumb_folded:
        return False

    # Ujung keempat jari relatif berdekatan.
    tips = [
        points[8],
        points[12],
        points[16],
        points[20]
    ]

    fingers_together = all(
        distance(tips[i], tips[i + 1]) < palm_width * 0.55
        for i in range(3)
    )

    return fingers_together


# ==========================================
# PROGRAM UTAMA
# ==========================================

def main():
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Webcam tidak dapat dibuka.")
        return

    # Status deteksi per tangan.
    streak = {
        "Left": 0,
        "Right": 0
    }

    # Status B yang sudah lolos pemeriksaan 5 frame.
    qualified_hands = set()

    # Status terakhir untuk menghindari pencetakan
    # pesan berulang kali.
    event_was_triggered = False

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    ) as hands:

        print("=" * 45)
        print("SAFE SPACE - SIBI LETTER B")
        print(f"Camera ID       : {CAMERA_ID}")
        print(f"Stable duration : {STABLE_SECONDS} seconds")
        print(f"Cooldown        : {COOLDOWN_SECONDS} seconds")
        print(f"Reset duration  : {RESET_SECONDS} seconds")
        print("Tekan Q untuk keluar.")
        print("=" * 45)

        while True:
            success, frame = camera.read()

            if not success:
                print("Gagal membaca webcam.")
                break

            # Membuat tampilan seperti cermin.
            frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            results = hands.process(rgb)

            current_hands = set()
            current_qualified_hands = set()

            if results.multi_hand_landmarks:
                for i, hand_landmarks in enumerate(
                    results.multi_hand_landmarks
                ):
                    points = hand_landmarks.landmark

                    hand_label = "Unknown"

                    if results.multi_handedness:
                        hand_label = (
                            results.multi_handedness[i]
                            .classification[0]
                            .label
                        )

                    if hand_label not in streak:
                        hand_label = "Right"

                    current_hands.add(hand_label)

                    mp_draw.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                    )

                    # Deteksi bentuk tangan.
                    is_b = detect_letter_b(points)

                    if is_b:
                        streak[hand_label] += 1
                    else:
                        streak[hand_label] = 0

                    # Deteksi harus lolos sejumlah frame.
                    if streak[hand_label] >= REQUIRED_FRAMES:
                        current_qualified_hands.add(hand_label)

                        label = (
                            f"LETTER B - {hand_label.upper()} HAND"
                        )
                        color = (0, 255, 0)

                    else:
                        label = (
                            f"CHECKING - {hand_label.upper()} HAND"
                        )
                        color = (0, 255, 255)

                    cv2.putText(
                        frame,
                        label,
                        (20, 40 + 35 * i),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        color,
                        2,
                    )

            # Reset streak jika tangan tidak lagi terdeteksi.
            for side in streak:
                if side not in current_hands:
                    streak[side] = 0

            # ------------------------------------------
            # ANTI-SPAM
            # ------------------------------------------

            # Untuk satu kamera, event dipicu jika minimal
            # satu tangan memenuhi kriteria deteksi.
            is_b_qualified = bool(current_qualified_hands)

            should_send_event = anti_spam.update(
                is_b_qualified
            )

            if should_send_event:
                detected_hand = ", ".join(
                    sorted(current_qualified_hands)
                )

                print()
                print("=" * 45)
                print("[ALERT] EVENT BARU")
                print(f"Camera ID : {CAMERA_ID}")
                print(f"Isyarat   : B")
                print(f"Tangan    : {detected_hand}")
                print("=" * 45)

                # TODO:
                # Kirim event ke backend Next.js di sini.
                #
                # Contoh setelah API siap:
                # send_event_to_backend(
                #     camera_id=CAMERA_ID,
                #     gesture="B",
                #     hand=detected_hand
                # )

                event_was_triggered = True

            # Tampilkan status anti-spam.
            if is_b_qualified:
                if anti_spam.event_active:
                    status_text = "EVENT ACTIVE - NO REPEAT"
                    status_color = (0, 165, 255)
                else:
                    status_text = "B DETECTED - ANTI-SPAM"
                    status_color = (0, 255, 255)
            else:
                status_text = "WAITING FOR GESTURE"
                status_color = (255, 255, 255)

            cv2.putText(
                frame,
                status_text,
                (20, frame.shape[0] - 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                status_color,
                2,
            )

            cv2.putText(
                frame,
                f"Camera: {CAMERA_ID}",
                (20, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
            )

            if not current_hands:
                cv2.putText(
                    frame,
                    "NO HAND DETECTED",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )

            cv2.imshow(
                "SAFE SPACE - SIBI Letter B",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    camera.release()
    cv2.destroyAllWindows()

    print("Program selesai.")


if __name__ == "__main__":
    main()
