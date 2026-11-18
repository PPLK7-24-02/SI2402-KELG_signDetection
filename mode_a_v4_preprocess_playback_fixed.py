"""SAFE SPACE US-19 V4: offline detection, validate full-frame output, play at 1x.

Does not modify cctv_v4.py or hardcode event times/person IDs.
Requires cctv_v4.py to actually write one annotated output frame per source frame.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path


def video_info(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f'Tidak bisa membuka video: {path}')
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or fps <= 0:
            raise RuntimeError(f'FPS tidak valid: {path}')
        return fps, count
    finally:
        cap.release()


def parse_args():
    p = argparse.ArgumentParser(description='Preprocess V4 full-frame lalu playback 1x')
    p.add_argument('video', help='Video CCTV asli')
    p.add_argument('--output', default='hasil_testing.mp4')
    p.add_argument('--report', default='hasil_testing.json')
    p.add_argument('--display-width', type=int, default=960)
    p.add_argument('--window-width', type=int, default=960)
    p.add_argument('--play-only', action='store_true')
    p.add_argument('--no-play', action='store_true')
    p.add_argument('--pose-imgsz', type=int)
    p.add_argument('--pose-every', type=int)
    p.add_argument('--roi-size', type=int)
    p.add_argument('--rotations')
    a = p.parse_args()
    if a.play_only and a.no_play:
        p.error('--play-only tidak bisa digabung --no-play')
    if not Path(a.video).is_file():
        p.error(f'Video sumber tidak ditemukan: {a.video}')
    if Path(a.video).resolve() == Path(a.output).resolve():
        p.error('Output tidak boleh menimpa video sumber')
    if a.display_width < 320 or a.window_width < 320:
        p.error('Lebar tampilan minimal 320')
    return a


def preprocess(a):
    source_fps, source_count = video_info(a.video)
    detector = Path(__file__).resolve().with_name('cctv_v4.py')
    if not detector.is_file():
        raise RuntimeError('cctv_v4.py harus ada di folder yang sama')
    cmd = [sys.executable, str(detector), a.video,
           '--output', a.output, '--report', a.report,
           '--display-width', str(a.display_width),
           '--every', '1']
    for name in ('pose_imgsz', 'pose_every', 'roi_size', 'rotations'):
        value = getattr(a, name)
        if value is not None:
            cmd.extend(['--' + name.replace('_', '-'), str(value)])
    print(f'[SUMBER] {source_count} frame, {source_fps:.3f} FPS', flush=True)
    print('[PROSES] Menjalankan deteksi V4 pada setiap frame. Ini bisa lama.', flush=True)
    subprocess.run(cmd, check=True, cwd=str(detector.parent))
    out_fps, out_count = video_info(a.output)
    print(f'[HASIL] {out_count} frame, {out_fps:.3f} FPS', flush=True)
    validate(source_count, source_fps, out_count, out_fps)
    if Path(a.report).is_file():
        report = json.loads(Path(a.report).read_text(encoding='utf-8'))
        print(f"[EVENT] {report.get('event_count', '?')} kandidat (perlu verifikasi)", flush=True)


def validate(src_count, src_fps, out_count, out_fps):
    # Some codecs may report one frame more/less; tolerate a tiny difference.
    if src_count > 0 and abs(src_count - out_count) > 1:
        raise RuntimeError(
            f'Output hanya {out_count} dari {src_count} frame sumber. '
            'V4 masih membuang frame saat menulis MP4. '
            'Jangan dipaksa menjadi 1x dengan menurunkan FPS: hasil akan patah-patah. '
            'Perlu ubah bagian penulisan frame di cctv_v4.py atau buat '
            'renderer terpisah yang mempertahankan seluruh frame asli.'
        )
    if abs(src_fps - out_fps) > max(.5, .02 * src_fps):
        raise RuntimeError(
            f'FPS output ({out_fps:.2f}) tidak sama dengan sumber ({src_fps:.2f}). '
            'Penulis MP4 di cctv_v4.py perlu menggunakan FPS sumber.'
        )


def playback(path, width):
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f'Tidak dapat membuka: {path}')
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    title = 'SAFE SPACE V4 | HASIL DETEKSI 1x | Q keluar | SPACE pause'
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if w > 0 and h > 0:
        cv2.resizeWindow(title, width, round(width * h / w))
    index = 0
    paused = False
    clock_start = time.monotonic()
    try:
        while True:
            if paused:
                key = cv2.waitKey(30) & 0xFF
                if key in (ord('q'), 27):
                    break
                if key == 32:
                    paused = False
                    clock_start = time.monotonic() - index / fps
                continue
            ok, frame = cap.read()
            if not ok:
                break
            cv2.imshow(title, frame)
            index += 1
            deadline = clock_start + index / fps
            # Wait for the next presentation time. Never intentionally skip frames.
            while True:
                remaining = deadline - time.monotonic()
                key = cv2.waitKey(max(1, min(20, round(remaining * 1000)))) & 0xFF
                if key in (ord('q'), 27):
                    return
                if key == 32:
                    paused = True
                    break
                if remaining <= 0:
                    break
    finally:
        cap.release()
        cv2.destroyWindow(title)


def main():
    a = parse_args()
    try:
        src_fps, src_count = video_info(a.video)
        if not a.play_only:
            preprocess(a)
        else:
            out_fps, out_count = video_info(a.output)
            print(f'[CHECK] sumber={src_count} frame; output={out_count} frame', flush=True)
            validate(src_count, src_fps, out_count, out_fps)
        if not a.no_play:
            playback(a.output, a.window_width)
    except (OSError, RuntimeError, subprocess.CalledProcessError, ValueError) as exc:
        print(f'[ERROR] {exc}', file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
