"""SAFE SPACE US-19: show V4 detections immediately for MP4 or a real camera.

Uses cctv_v4.py unchanged. Video default is 'analysis': frame-ordered
processing, visible as it happens (may be slower than 1x). 'realtime' mode
tries 1x and can skip frames/detections. No hardcoded times/identities.
"""
from __future__ import annotations
import argparse
import json
import math
import threading
import time
from pathlib import Path

import cv2
from cctv_v4 import (PersonTracker, GestureState, run_pose, wrist_rois,
                     scan_roi, update_state, EDGES)


def get_kind(source):
    s = str(source)
    if s.isdecimal():
        return 'camera', int(s)
    if s.lower().startswith(('rtsp://', 'http://', 'https://')):
        return 'camera', s
    return 'video', s


class CameraReader:
    """Capture camera in parallel and only retain newest frame."""
    def __init__(self, source, width, height):
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f'Tidak dapat membuka kamera: {source}')
        if isinstance(source, int):
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.lock = threading.Lock()
        self.frame = None
        self.running = True
        self.seq = 0
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.04)
                continue
            with self.lock:
                self.frame = frame
                self.seq += 1

    def read(self, last):
        with self.lock:
            if self.frame is None or self.seq == last:
                return None, last
            return self.frame.copy(), self.seq

    def close(self):
        self.running = False
        self.thread.join(timeout=1.5)
        self.cap.release()


def opts(argv=None):
    p = argparse.ArgumentParser(description='SAFE SPACE V4 | LIVE VIEW kamera atau testing MP4')
    p.add_argument('--source', default='0', help='0 / 1 / RTSP URL / MP4 path')
    p.add_argument('--show', action='store_true', help='Konsistensi dengan command sebelumnya; view selalu aktif')
    p.add_argument('--mode', choices=('analysis', 'realtime'), default='analysis',
                   help='MP4 analysis: tampil langsung & deteksi berurutan; realtime: target 1x tetapi bisa skip')
    p.add_argument('--output', default='hasil_testing_live.mp4')
    p.add_argument('--report', default='hasil_testing_live.json')
    p.add_argument('--no-save', action='store_true')
    p.add_argument('--display-width', type=int, default=960)
    p.add_argument('--camera-width', type=int, default=1280)
    p.add_argument('--camera-height', type=int, default=720)
    p.add_argument('--pose-model', default='yolo11n-pose.pt')
    p.add_argument('--pose-imgsz', type=int, default=1280)
    p.add_argument('--pose-confidence', type=float, default=.35)
    p.add_argument('--max-people', type=int, default=8)
    p.add_argument('--every', type=int, default=4, help='Deteksi setiap N frame video (default sama V4 offline)')
    p.add_argument('--pose-every', type=int, default=3)
    p.add_argument('--roi-scale', type=float, default=1.25)
    p.add_argument('--roi-size', type=int, default=512)
    p.add_argument('--rotations', default='0,90,270')
    p.add_argument('--min-hand-px', type=int, default=22)
    p.add_argument('--gesture-threshold', type=float, default=.77)
    p.add_argument('--hold-seconds', type=float, default=.85)
    p.add_argument('--hold-ratio', type=float, default=.85)
    p.add_argument('--release-seconds', type=float, default=.55)
    p.add_argument('--cooldown-seconds', type=float, default=5.0)
    p.add_argument('--raised-tolerance', type=float, default=.16)
    args = p.parse_args(argv)
    args.angles = [int(s.strip()) for s in args.rotations.split(',')]
    if not args.angles or any(a not in (0, 90, 180, 270) for a in args.angles):
        p.error('Invalid rotations')
    if args.every < 1 or args.pose_every < 1 or args.roi_size < 128 or args.display_width < 320:
        p.error('Invalid processing parameter')
    if not 0 < args.hold_ratio <= 1:
        p.error('Invalid hold_ratio')
    kind, src = get_kind(args.source)
    if kind == 'video' and Path(src).resolve() == Path(args.output).resolve():
        p.error('Output tidak boleh sama dengan file video input')
    return args


def hud(frame, now, tracks, found, event_count, alert, width, status):
    h, w = frame.shape[:2]
    factor = width / w
    vis = cv2.resize(frame, (width, round(h * factor)), interpolation=cv2.INTER_AREA)
    xy = lambda p: (int(p[0] * factor), int(p[1] * factor))
    on_alert = alert is not None and now - alert[0] < 3
    for tr in tracks.values():
        active = on_alert and tr.ident == alert[1]
        clr = (0, 0, 235) if active else (230, 175, 50)
        cv2.rectangle(vis, xy(tr.box[:2]), xy(tr.box[2:]), clr, 3 if active else 2)
        x, y = xy(tr.box[:2])
        cv2.putText(vis, f'ORANG {tr.ident}', (x, max(115, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, .58, clr, 2)
    for hit in found:
        score = hit['score']
        points = hit['points']
        green = hit['candidate']
        clr = (30, 225, 30) if green else (0, 190, 255)
        for i, j in EDGES:
            cv2.line(vis, xy(points[i]), xy(points[j]), clr, 2)
        for point in points:
            cv2.circle(vis, xy(point), 2, clr, -1)
        x, y = xy(points[0])
        tag = f'B? {score:.2f}' if green else 'TANGAN'
        cv2.putText(vis, tag, (x + 5, max(115, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, .52, clr, 2)
    cv2.rectangle(vis, (0, 0), (width, 101), (28, 25, 23), -1)
    cv2.putText(vis, 'SAFE SPACE | PEMANTAUAN GESTURE B', (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX, .68, (255,255,255), 2)
    cv2.putText(vis, f'Waktu {int(now//60):02d}:{int(now%60):02d}  '
                f'Orang {len(tracks)}  Tangan {len(found)}  Kejadian {event_count}',
                (12, 62), cv2.FONT_HERSHEY_SIMPLEX, .56, (245,245,245), 1)
    cv2.putText(vis, status, (12, 89), cv2.FONT_HERSHEY_SIMPLEX, .53,
                (90, 220, 90) if not on_alert else (90, 180, 255), 1)
    if on_alert:
        cv2.rectangle(vis, (0, 101), (width, 145), (0, 0, 180), -1)
        cv2.putText(vis, f'POTENSI B - ORANG {alert[1]} TANGAN {alert[2]} - PERLU VERIFIKASI',
                    (10, 131), cv2.FONT_HERSHEY_SIMPLEX, .55, (255,255,255), 2)
    return vis


def run(argv=None):
    args = opts(argv)
    kind, source = get_kind(args.source)
    if kind == 'video' and not Path(source).is_file():
        raise SystemExit(f'Video tidak ditemukan: {source}')
    from ultralytics import YOLO
    import mediapipe as mp
    import torch
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print(f'[GPU] YOLO: {device}', flush=True)
    pose = YOLO(args.pose_model)
    pose.to(device)
    hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2,
                                    min_detection_confidence=.55, min_tracking_confidence=.45)
    cam = None
    cap = None
    writer = None
    start = time.monotonic()
    if kind == 'video':
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise SystemExit(f'Video gagal dibuka: {source}')
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            fps = 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        min_hits = max(3, math.ceil(args.hold_seconds / (args.every / fps) * .65))
        print(f'[TESTING LIVE] {fps:.2f} FPS, total {total} frame | mode={args.mode}', flush=True)
        print('[INFO] Mode analysis: jendela langsung terbuka; video dapat lebih lambat dari 1x.', flush=True)
    else:
        cam = CameraReader(source, args.camera_width, args.camera_height)
        fps = 30.0
        min_hits = 3
        print('[KAMERA LIVE] Memantau webcam/RTSP', flush=True)
    tracker = PersonTracker(max_age=max(35, args.every * args.pose_every * 4))
    events = []
    last_alert = (-1e9, None, None)
    found = []
    seen = 0
    analyzed = 0
    pose_ticks = 0
    last_cam_seq = -1
    output_fps = fps if kind == 'video' else 10.0
    window = 'SAFE SPACE US-19 | TESTING LIVE / KAMERA | Q keluar'
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    try:
        while True:
            if kind == 'video':
                if args.mode == 'realtime':
                    elapsed = time.monotonic() - start
                    target = int(elapsed * fps)
                    while seen < target:
                        if not cap.grab():
                            break
                        seen += 1
                ok, frame = cap.read()
                if not ok:
                    break
                frame_no = seen
                seen += 1
                now = frame_no / fps
            else:
                frame, camera_seq = cam.read(last_cam_seq)
                if frame is None:
                    if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                        break
                    time.sleep(.005)
                    continue
                last_cam_seq = camera_seq
                frame_no = seen
                seen += 1
                now = time.monotonic() - start
            h, w = frame.shape[:2]
            should_analyze = kind == 'camera' or frame_no % args.every == 0
            if should_analyze:
                if pose_ticks % args.pose_every == 0 or not tracker.tracks:
                    tracker.update(run_pose(pose, frame, args.pose_imgsz,
                                            args.pose_confidence, args.max_people), frame_no)
                pose_ticks += 1
                fresh = [tr for tr in tracker.tracks.values()
                         if frame_no - tr.last_frame <= (args.every * args.pose_every * 2 if kind=='video' else args.pose_every*2)]
                rois = []
                for tr in fresh:
                    rois.extend(wrist_rois(tr, w, h, args.roi_scale,
                                           raise_tolerance=args.raised_tolerance))
                found = []
                for roi in rois:
                    hit = scan_roi(hands, frame, roi, args.angles, args.roi_size,
                                   args.min_hand_px, args.gesture_threshold)
                    if hit is not None:
                        found.append(hit)
                best = {}
                for hit in found:
                    key = (hit['person_id'], hit['side'])
                    if key not in best or hit['wrist_distance'] < best[key]['wrist_distance']:
                        best[key] = hit
                found = list(best.values())
                positives = {key for key, hit in best.items() if hit['candidate']}
                for tr in fresh:
                    for side in ('L', 'R'):
                        state = tr.states.setdefault(side, GestureState())
                        if update_state(state, now, (tr.ident, side) in positives,
                                        args.hold_seconds, args.hold_ratio,
                                        args.release_seconds, args.cooldown_seconds, min_hits):
                            hit = best[(tr.ident, side)]
                            event = {'time_seconds': round(now, 3), 'person_id': tr.ident,
                                     'hand': side, 'event_type': 'POTENTIAL_SIBI_B_REVIEW',
                                     'verified': False, 'score': hit['score'],
                                     'method': 'v4_live_view_landmark_geometry_temporal'}
                            events.append(event)
                            last_alert = (now, tr.ident, side)
                            print(f'[GESTURE B?] {now:.2f}s ORANG {tr.ident} TANGAN {side}', flush=True)
                analyzed += 1
            status = 'MONITORING AKTIF - GESTURE B DIPERIKSA'
            if kind=='video' and args.mode == 'analysis':
                status = 'TESTING LIVE - FRAME DIPERIKSA BERURUTAN'
            vis = hud(frame, now, tracker.tracks, found, len(events), last_alert, args.display_width, status)
            cv2.imshow(window, vis)
            if not args.no_save:
                if writer is None:
                    oh, ow = vis.shape[:2]
                    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*'mp4v'),
                                             output_fps, (ow, oh))
                    if not writer.isOpened():
                        raise RuntimeError('Output MP4 gagal dibuat')
                writer.write(vis)
            if analyzed and analyzed % 40 == 0 and should_analyze:
                print(f'[PROGRES] {seen}/{total if kind=="video" else "kamera"} | '
                      f'AI={analyzed} | gesture={len(events)}', flush=True)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            if key == 32 and kind == 'video':
                while True:
                    key = cv2.waitKey(25) & 0xFF
                    if key in (ord('q'), 27, 32):
                        break
                if key in (ord('q'), 27): break
            if kind == 'video' and args.mode == 'realtime':
                deadline = seen / fps - (time.monotonic() - start)
                if deadline > 0:
                    time.sleep(min(.01, deadline))
    finally:
        if cap is not None: cap.release()
        if cam is not None: cam.close()
        hands.close()
        if writer is not None: writer.release()
        cv2.destroyAllWindows()
        report = {'source': args.source, 'source_type': kind,
                  'mode': f'v4_live_{args.mode if kind=="video" else "camera"}',
                  'processed_source_frames': seen, 'ai_processed_frames': analyzed,
                  'event_count': len(events), 'events': events,
                  'trained_model': False, 'verified_events': 0,
                  'note': 'Candidate gestures only, human review required. '
                          'Analysis playback can be slower than 1x. Realtime playback may miss gestures.'}
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
        print(f'[SELESAI] AI={analyzed} | event={len(events)} | laporan={args.report}', flush=True)


if __name__ == '__main__':
    run()
