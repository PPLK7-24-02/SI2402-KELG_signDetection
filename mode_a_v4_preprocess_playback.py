"""SAFE SPACE US-19 | V4 offline preprocessing + automatic 1x playback.

Uses cctv_v4.py unchanged. Does not hardcode event times or person IDs.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def arguments(argv=None):
    p = argparse.ArgumentParser(description='SAFE SPACE V4: preprocess then play annotated MP4 at 1x')
    p.add_argument('video', help='Path to original CCTV video')
    p.add_argument('--output', default='hasil_testing.mp4')
    p.add_argument('--report', default='hasil_testing.json')
    p.add_argument('--display-width', type=int, default=1280)
    p.add_argument('--window-width', type=int, default=1280, help='Playback window width; 0 uses video dimensions')
    p.add_argument('--no-play', action='store_true', help='Only preprocess; do not open playback')
    p.add_argument('--play-only', action='store_true', help='Play existing output without preprocessing')
    p.add_argument('--pose-imgsz', type=int, default=None)
    p.add_argument('--every', type=int, default=None)
    p.add_argument('--pose-every', type=int, default=None)
    p.add_argument('--roi-size', type=int, default=None)
    p.add_argument('--rotations', default=None)
    args = p.parse_args(argv)
    if args.no_play and args.play_only:
        p.error('--no-play and --play-only cannot be combined')
    if args.display_width < 320 or args.window_width < 0:
        p.error('Invalid display width')
    if not args.play_only:
        src = Path(args.video).resolve()
        if not src.is_file():
            p.error(f'Video input tidak ditemukan: {src}')
        if src == Path(args.output).resolve():
            p.error('Output MP4 harus berbeda dari video input')
    return args


def preprocess(args):
    detector = Path(__file__).resolve().with_name('cctv_v4.py')
    if not detector.is_file():
        raise FileNotFoundError(f'cctv_v4.py tidak ditemukan di folder yang sama: {detector.parent}')
    cmd = [sys.executable, str(detector), args.video,
           '--output', args.output, '--report', args.report,
           '--display-width', str(args.display_width)]
    for flag, val in [('pose-imgsz', args.pose_imgsz), ('every', args.every),
                      ('pose-every', args.pose_every), ('roi-size', args.roi_size),
                      ('rotations', args.rotations)]:
        if val is not None:
            cmd.extend(['--' + flag, str(val)])
    print('[TAHAP 1/2] Preprocessing video dengan V4 asli (tanpa --show)...', flush=True)
    print('[INFO] Deteksi bisa lebih lama dari durasi video, ini normal.', flush=True)
    subprocess.run(cmd, check=True, cwd=str(detector.parent))
    out = Path(args.output)
    report = Path(args.report)
    if not out.is_file() or out.stat().st_size == 0:
        raise RuntimeError('Preprocessing selesai tetapi MP4 tidak tersedia atau kosong')
    if not report.is_file():
        raise RuntimeError('Preprocessing selesai tetapi laporan JSON tidak ditemukan')
    data = json.loads(report.read_text(encoding='utf-8'))
    print(f"[HASIL] {data.get('event_count', 0)} kandidat gesture B (perlu verifikasi manusia)", flush=True)
    print(f'[OUTPUT] {out.resolve()} | {report.resolve()}', flush=True)


def playback(path, window_width):
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError('OpenCV belum terpasang: python -m pip install opencv-python') from exc
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f'Tidak bisa membuka MP4 untuk playback: {path}')
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not (0 < fps < 240):
        fps = 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    title = 'SAFE SPACE US-19 V4 | PLAYBACK 1x | Q/Esc keluar | Space jeda'
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    if window_width:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if w and h:
            cv2.resizeWindow(title, window_width, round(h * window_width / w))
    print(f'[TAHAP 2/2] Playback 1x: {fps:.2f} FPS, {total} frame. Tekan Q/Esc untuk keluar, Space untuk pause.', flush=True)
    start = time.monotonic()
    index = 0
    paused = False
    pause_start = None
    last_frame = None
    try:
        while index < total or total <= 0:
            if paused:
                key = cv2.waitKey(25) & 0xFF
                if key in (ord('q'), 27):
                    break
                if key == 32:
                    paused = False
                    start += time.monotonic() - pause_start
                continue
            # Follow video timestamps rather than inference speed.
            target = int((time.monotonic() - start) * fps)
            if target < index:
                key = cv2.waitKey(min(20, max(1, int((index - target) / fps * 1000)))) & 0xFF
                if key in (ord('q'), 27):
                    break
                if key == 32:
                    paused = True
                    pause_start = time.monotonic()
                continue
            # Skip overdue frames to keep real-time playback if rendering lags.
            if target > index + 1:
                skip = target - index
                if total > 0:
                    skip = min(skip, total - index - 1)
                for _ in range(max(0, skip)):
                    if not cap.grab():
                        return
                    index += 1
            ok, frame = cap.read()
            if not ok:
                break
            index += 1
            last_frame = frame
            cv2.imshow(title, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            if key == 32:
                paused = True
                pause_start = time.monotonic()
    finally:
        cap.release()
        cv2.destroyWindow(title)
    print('[SELESAI] Playback ditutup.', flush=True)


def main(argv=None):
    args = arguments(argv)
    try:
        if not args.play_only:
            preprocess(args)
        if not args.no_play:
            path = Path(args.output).resolve()
            if not path.is_file():
                raise FileNotFoundError(f'File playback tidak ditemukan: {path}')
            playback(path, args.window_width)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f'[ERROR] {exc}', file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
