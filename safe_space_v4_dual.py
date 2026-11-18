"""SAFE SPACE US-19: same V4 detection, two input types.

MP4: complete offline V4 preprocessing, verify every output frame, then 1x playback.
Webcam / RTSP: delegate to the existing asynchronous V4 live runner.
Does NOT change cctv_v4.py or hardcode gesture moments/person IDs.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent


def classify_source(value: str):
    value = str(value)
    if value.isdecimal():
        return "camera", value
    if value.lower().startswith(("rtsp://", "rtsps://", "http://", "https://")):
        return "camera", value
    return "video", value


def video_info(path: Path):
    import cv2
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Video tidak bisa dibuka: {path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or not (0 < fps < 240):
            raise RuntimeError(f"FPS tidak valid pada video: {path}")
        return fps, count
    finally:
        capture.release()


def check_complete(src_fps, src_count, result_fps, result_count):
    if src_count > 0 and abs(src_count - result_count) > 1:
        raise RuntimeError(
            f"Hasil MP4 hanya {result_count} frame dari {src_count} frame sumber. "
            "Playback 1x dibatalkan agar tidak terlihat seperti slideshow. "
            "Pastikan menggunakan cctv_v4.py offline, bukan rekaman live 10 FPS."
        )
    if abs(src_fps - result_fps) > max(.5, src_fps * .02):
        raise RuntimeError(
            f"FPS sumber {src_fps:.3f} tetapi FPS hasil {result_fps:.3f}. "
            "Playback dibatalkan agar waktunya tidak keliru."
        )


def playback(path: Path, window_width: int):
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Gagal memutar {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not 0 < fps < 240:
        cap.release()
        raise RuntimeError("FPS playback tidak valid")
    title = "SAFE SPACE V4 | HASIL DETEKSI | SPACE jeda | Q keluar"
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width and height:
        cv2.resizeWindow(title, window_width, max(200, round(height * window_width / width)))
    print(f"[PLAYBACK] Deteksi sudah selesai; memutar {fps:.2f} FPS pada 1x", flush=True)
    frame_idx = 0
    paused = False
    started = time.perf_counter()
    try:
        while True:
            if paused:
                key = cv2.waitKey(30) & 0xFF
                if key in (ord('q'), 27):
                    break
                if key == 32:
                    paused = False
                    started = time.perf_counter() - frame_idx / fps
                continue
            ok, frame = cap.read()
            if not ok:
                break
            cv2.imshow(title, frame)
            frame_idx += 1
            deadline = started + frame_idx / fps
            while True:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    key = cv2.waitKey(1) & 0xFF
                else:
                    key = cv2.waitKey(max(1, min(15, int(remaining * 1000)))) & 0xFF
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


def make_video_command(args, detector):
    command = [sys.executable, str(detector), args.source,
               '--output', args.output, '--report', args.report,
               '--display-width', str(args.display_width)]
    for arg in ('every', 'pose_every', 'pose_imgsz', 'roi_size', 'rotations'):
        value = getattr(args, arg)
        if value is not None:
            command.extend(['--' + arg.replace('_', '-'), str(value)])
    return command


def run_video(args):
    source = Path(args.source).resolve()
    output = Path(args.output).resolve()
    report = Path(args.report).resolve()
    if not source.is_file():
        raise RuntimeError(f"Video sumber tidak ada: {source}")
    if source == output:
        raise RuntimeError("File output dan video input tidak boleh sama")
    if not args.play_only:
        detector = PROJECT / 'cctv_v4.py'
        if not detector.is_file():
            raise RuntimeError("Letakkan file ini sejajar dengan cctv_v4.py")
    fps, count = video_info(source)
    print(f"[TESTING] Sumber {count} frame pada {fps:.3f} FPS", flush=True)
    if not args.play_only:
        output.parent.mkdir(parents=True, exist_ok=True)
        report.parent.mkdir(parents=True, exist_ok=True)
        # Remove old outputs so failed processing cannot silently reuse stale files.
        for file in (output, report):
            if file.exists():
                file.unlink()
        print("[PROSES] V4 offline menganalisis video berurutan. "
              "Lamanya proses tidak mempengaruhi FPS output.", flush=True)
        command = make_video_command(args, detector)
        subprocess.run(command, check=True, cwd=str(PROJECT))
    if not output.is_file() or not report.is_file():
        raise RuntimeError("MP4 atau JSON hasil V4 tidak ditemukan")
    out_fps, out_count = video_info(output)
    print(f"[HASIL] {out_count} frame pada {out_fps:.3f} FPS", flush=True)
    check_complete(fps, count, out_fps, out_count)
    data = json.loads(report.read_text(encoding='utf-8'))
    print(f"[EVENT] {data.get('event_count', 0)} kandidat B (perlu verifikasi)", flush=True)
    if not args.no_play:
        playback(output, args.window_width)


def make_camera_command(args, runner):
    cmd = [sys.executable, str(runner), '--source', args.source, '--show',
           '--report', args.report, '--display-width', str(args.display_width)]
    if args.save:
        cmd.extend(['--save', '--output', args.output])
    for name in ('pose_imgsz', 'pose_every', 'roi_size', 'rotations'):
        val = getattr(args, name)
        if val is not None:
            cmd.extend(['--' + name.replace('_', '-'), str(val)])
    if args.ai_width is not None:
        cmd.extend(['--ai-width', str(args.ai_width)])
    return cmd


def run_camera(args):
    runner = PROJECT / 'safe_space_1x_fixed.py'
    if not runner.is_file():
        raise RuntimeError("Mode kamera memerlukan safe_space_1x_fixed.py lama di folder yang sama")
    print("[KAMERA] Live view aktif; frame terbaru dipakai AI V4.", flush=True)
    subprocess.run(make_camera_command(args, runner), check=True, cwd=str(PROJECT))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="SAFE SPACE V4 | satu detektor, MP4 testing atau kamera nyata")
    p.add_argument('--source', default='0', help='0/1 (kamera), RTSP URL, atau video .mp4')
    p.add_argument('--show', action='store_true', help='Kompatibilitas; mode kamera tampil live, video playback otomatis')
    p.add_argument('--output', default='hasil_testing.mp4')
    p.add_argument('--report', default='hasil_testing.json')
    p.add_argument('--save', action='store_true', help='Kamera: simpan frame dianalisis; video testing selalu simpan MP4')
    p.add_argument('--no-play', action='store_true', help='Video: hanya preprocessing tanpa playback')
    p.add_argument('--play-only', action='store_true', help='Video: putar MP4 hasil lama yang telah diverifikasi')
    p.add_argument('--display-width', type=int, default=960)
    p.add_argument('--window-width', type=int, default=960)
    p.add_argument('--ai-width', type=int, default=None, help='Kamera saja')
    p.add_argument('--pose-imgsz', type=int, default=None)
    p.add_argument('--pose-every', type=int, default=None)
    p.add_argument('--roi-size', type=int, default=None)
    p.add_argument('--rotations', default=None)
    p.add_argument('--every', type=int, default=None, help='Video: sampling V4; default mengikuti cctv_v4.py')
    a = p.parse_args(argv)
    if a.no_play and a.play_only:
        p.error('--no-play dan --play-only tidak boleh bersamaan')
    if min(a.display_width, a.window_width) < 320:
        p.error('Lebar tampilan minimal 320')
    if a.every is not None and a.every < 1:
        p.error('--every harus >=1')
    return a


def main(argv=None):
    args = parse_args(argv)
    try:
        kind, _ = classify_source(args.source)
        if kind == 'camera':
            if args.play_only or args.no_play or args.every is not None:
                raise RuntimeError('Argumen khusus video tidak bisa dipakai untuk kamera')
            run_camera(args)
        else:
            run_video(args)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f'[ERROR] {exc}', file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
