"""Playback hasil V4 pada 1x dengan HUD bahasa Indonesia; tidak mengubah detektor.

Input adalah MP4 hasil preprocessing V4, bukan video CCTV mentah.
"""
import argparse
import json
import math
import time
from pathlib import Path
import cv2


def main():
    p = argparse.ArgumentParser(description='SAFE SPACE V4 playback 1x dengan HUD jelas')
    p.add_argument('--video', default='hasil_testing.mp4')
    p.add_argument('--report', default='hasil_testing.json')
    p.add_argument('--width', type=int, default=960)
    p.add_argument('--alert-duration', type=float, default=1.8)
    p.add_argument('--source-video', default=None, help='Video CCTV asli untuk menghitung durasi 1x')
    p.add_argument('--speed', type=float, default=1.0, help='Kecepatan playback, default 1x')
    args = p.parse_args()
    if args.speed <= 0:
        p.error('--speed harus lebih besar dari 0')
    if args.width < 320:
        p.error('--width minimal 320')
    video = Path(args.video)
    if not video.is_file():
        p.error(f'File video tidak ditemukan: {video}')
    report = Path(args.report)
    events = []
    if report.is_file():
        data = json.loads(report.read_text(encoding='utf-8'))
        events = sorted((e for e in data.get('events', []) if isinstance(e.get('time_seconds'), (int, float))), key=lambda e: e['time_seconds'])
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit('Gagal membuka video')
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if total_frames > 0 else 0
    if args.source_video:
        source = cv2.VideoCapture(args.source_video)
        if not source.isOpened():
            raise SystemExit(f'Gagal membuka video sumber: {args.source_video}')
        sfps = source.get(cv2.CAP_PROP_FPS)
        sn = source.get(cv2.CAP_PROP_FRAME_COUNT)
        source.release()
        if sfps <= 0 or sn <= 0 or total_frames <= 0:
            raise SystemExit('Metadata durasi video sumber tidak valid')
        duration = sn / sfps
        fps = total_frames / duration
    print(f'[PLAYBACK] {total_frames} frame | durasi target {duration:.2f} detik | FPS efektif {fps:.2f} | speed {args.speed}x', flush=True)
    title = 'SAFE SPACE | HASIL DETEKSI V4 | Q: Keluar | SPACE: Jeda'
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    paused = False
    idx = 0
    count = 0
    last_event = None
    start = time.perf_counter()
    last_vis = None
    try:
        while True:
            if paused:
                key = cv2.waitKey(30) & 0xFF
                if key in (ord('q'), 27):
                    break
                if key == 32:
                    paused = False
                    start = time.perf_counter() - idx / (fps * args.speed)
                continue
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            scaled_w = min(args.width, w)
            scaled_h = round(h * scaled_w / w)
            if scaled_w != w:
                frame = cv2.resize(frame, (scaled_w, scaled_h), interpolation=cv2.INTER_AREA)
            t = idx / fps
            while count < len(events) and events[count]['time_seconds'] <= t:
                last_event = events[count]
                count += 1
            # Draw HUD over existing detector text; retain boxes and landmarks in video.
            width = frame.shape[1]
            bar_h = 88
            cv2.rectangle(frame, (0, 0), (width, bar_h), (19, 29, 43), -1)
            cv2.putText(frame, 'SAFE SPACE  |  PEMANTAUAN GESTURE B', (16, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2, cv2.LINE_AA)
            m, s = divmod(int(t), 60)
            cv2.putText(frame, f'Waktu video: {m:02d}:{s:02d}    Kandidat terdeteksi: {count}', (16, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, .57, (208, 226, 245), 2, cv2.LINE_AA)
            active = last_event is not None and 0 <= t - last_event['time_seconds'] <= args.alert_duration
            if active:
                cv2.rectangle(frame, (0, 88), (width, 131), (10, 10, 190), -1)
                cv2.putText(frame, 'POTENSI GESTURE B - PERLU VERIFIKASI', (16, 116),
                            cv2.FONT_HERSHEY_SIMPLEX, .59, (255, 255, 255), 2, cv2.LINE_AA)
            else:
                cv2.putText(frame, 'Status: Memantau', (16, 79),
                            cv2.FONT_HERSHEY_SIMPLEX, .48, (125, 235, 170), 1, cv2.LINE_AA)
            cv2.imshow(title, frame)
            last_vis = frame
            idx += 1
            # Pace to source FPS, not AI inference speed.
            wait = max(1, int((start + idx / (fps * args.speed) - time.perf_counter()) * 1000))
            key = cv2.waitKey(min(wait, 1000)) & 0xFF
            if key in (ord('q'), 27):
                break
            if key == 32:
                paused = True
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print(f'[SELESAI] {idx} frame diputar; {count} kandidat muncul selama playback')


if __name__ == '__main__':
    main()
