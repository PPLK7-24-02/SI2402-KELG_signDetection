"""US-19: baca video CCTV MP4 -> MediaPipe -> B/NOT_B -> 2s stabil -> alert.

Dibanding versi lama: scan per-tile & rotasi, kualitas landmark,
fitur orientasi-kanonis, model ML baru, dan pelacakan per posisi tangan
(tidak lagi mencampur history semua orang dengan label Left/Right).
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
import json
from pathlib import Path

import cv2
import joblib
import numpy as np

from anti_spam import CameraAntiSpam
from cctv_features import FEATURE_VERSION, extract_features
from cctv_scanner import HandScanner


@dataclass
class Track:
    id: int
    center: tuple[float, float]
    palm_px: float
    last_frame: int
    scores: deque = field(default_factory=lambda: deque(maxlen=7))
    gestures: deque = field(default_factory=lambda: deque(maxlen=5))
    qualified: bool = False


class HandTracker:
    """Asosiasi sederhana antar frame; bukan identifikasi orang."""

    def __init__(self, max_miss=2):
        self.tracks: dict[int, Track] = {}
        self.next_id = 1
        self.max_miss = max_miss

    def associate(self, candidates, frame_idx):
        self.tracks = {k: t for k, t in self.tracks.items()
                       if frame_idx - t.last_frame <= self.max_miss + 1}
        used = set()
        pairs = []
        for cand in candidates:
            nearest, best = None, float('inf')
            for track_id, track in self.tracks.items():
                if track_id in used:
                    continue
                dist = float(np.linalg.norm(np.asarray(cand.center) - track.center))
                max_dist = max(35.0, 2.0 * max(track.palm_px, cand.palm_pixels))
                if dist < max_dist and dist < best:
                    nearest, best = track_id, dist
            if nearest is None:
                nearest = self.next_id
                self.next_id += 1
                self.tracks[nearest] = Track(nearest, cand.center,
                                             cand.palm_pixels, frame_idx)
            t = self.tracks[nearest]
            t.center = cand.center
            t.palm_px = cand.palm_pixels
            t.last_frame = frame_idx
            used.add(nearest)
            pairs.append((cand, t))
        return pairs

    def is_qualified(self, frame_idx):
        return any(t.qualified and 0 <= frame_idx - t.last_frame <= self.max_miss
                   for t in self.tracks.values())


def load_model(path, threshold_override=None):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Model belum ada: {path}. Kumpulkan NOT_B lalu train_model.py dulu.')
    obj = joblib.load(path)
    if not isinstance(obj, dict) or 'model' not in obj:
        raise ValueError('Model lama tidak memakai skema fitur versi 2; latih ulang dengan train_model.py baru.')
    if obj.get('feature_version') != FEATURE_VERSION:
        raise ValueError('feature_version model tidak cocok dengan cctv_features.py')
    model = obj['model']
    if 'B' not in model.classes_ or 'NOT_B' not in model.classes_:
        raise ValueError('Model harus punya kelas B dan NOT_B.')
    threshold = float(obj.get('threshold', 0.85) if threshold_override is None
                      else threshold_override)
    if not 0 < threshold <= 1:
        raise ValueError('Threshold harus di antara 0 dan 1.')
    return model, list(model.classes_).index('B'), threshold


def _render_landmarks(frame, landmarks, color):
    h, w = frame.shape[:2]
    pts = [(int(p.x * w), int(p.y * h)) for p in landmarks]
    edges = ((0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
             (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),
             (15,16),(13,17),(0,17),(17,18),(18,19),(19,20))
    for a, b in edges:
        cv2.line(frame, pts[a], pts[b], color, 2)
    for p in pts:
        cv2.circle(frame, p, 3, color, -1)


def process_video(video_path, mode='ml', model_path='hand_sign_b_model_v2.joblib',
                  annotated_path=None, flip=False, show=False, max_hands=2,
                  scan='tiled', rotations=(0,90), upscale=1.5,
                  min_bbox_px=18, min_palm_px=7, threshold=None,
                  roi=None, draw_all=False, progress_every=100):
    """Hasil dictionary bisa diuji langsung dengan pytest.

    roi: (x, y, w, h) opsional, koordinat video asli.
    """
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f'Video tidak ditemukan: {video_path}')
    if mode not in ('ml', 'heuristic'):
        raise ValueError('mode harus ml / heuristic')
    if mode == 'ml':
        model, b_idx, threshold = load_model(model_path, threshold)
    else:
        from geometry_b import detect_letter_b  # baseline lokal tanpa webcam
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OSError(f'Tidak dapat membaca video: {video_path}')
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        cap.release()
        raise ValueError('FPS video tidak valid')
    writer = None
    gate = CameraAntiSpam(stable_seconds=2.0, cooldown_seconds=30.0, reset_seconds=1.0)
    tracks = HandTracker(max_miss=2)
    count, frames_hands, qualified_frames, rejected, raw, detections = 0, 0, 0, 0, 0, 0
    alerts = []
    try:
        with HandScanner(scan=scan, rotations=rotations, max_hands=max_hands,
                         min_bbox_px=min_bbox_px, min_palm_px=min_palm_px,
                         upscale=upscale) as scanner:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if flip:
                    frame = cv2.flip(frame, 1)
                timestamp = count / fps
                if roi is not None:
                    x, y, rw, rh = roi
                    if x < 0 or y < 0 or rw <= 0 or rh <= 0 or x + rw > frame.shape[1] or y + rh > frame.shape[0]:
                        raise ValueError('ROI keluar dari ukuran frame video')
                candidates = scanner.scan_frame(frame, roi=roi)
                raw += scanner.last_stats['raw_candidates']
                rejected += scanner.last_stats['rejected_quality']
                detections += len(candidates)
                if candidates:
                    frames_hands += 1
                pairs = tracks.associate(candidates, count)
                for cand, track in pairs:
                    features = extract_features(cand.landmarks,
                                                frame.shape[1], frame.shape[0])
                    score = None
                    if mode == 'ml':
                        if features is not None:
                            score = float(model.predict_proba([features])[0][b_idx])
                            track.scores.append(score)
                        else:
                            track.scores.clear()
                        mean_score = (sum(track.scores) / len(track.scores)) if track.scores else 0
                        track.qualified = (len(track.scores) == 7 and mean_score >= threshold)
                        display = f'hand #{track.id} | B={mean_score:.2f}'
                    else:
                        gesture = bool(detect_letter_b(cand.landmarks))
                        track.gestures.append(gesture)
                        track.qualified = len(track.gestures) == 5 and all(track.gestures)
                        display = f'hand #{track.id} | heuristic {"B" if gesture else "NOT_B"}'
                    if annotated_path or show:
                        # Landmark di wajah yang lolos detektor tetap mungkin ada.
                        # Default: hanya gambar kandidat B (bukan semua kandidat tubuh).
                        interesting = (score is not None and score >= threshold) if mode == 'ml' else track.qualified
                        if draw_all or interesting:
                            color = (0, 220, 0) if interesting else (100, 100, 240)
                            _render_landmarks(frame, cand.landmarks, color)
                            x1, y1, x2, y2 = (int(v) for v in cand.bbox)
                            cv2.putText(frame, display, (x1, max(20, y1-8)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.53, color, 2)
                qualified = tracks.is_qualified(count)
                if qualified:
                    qualified_frames += 1
                fired = gate.update(qualified, now=timestamp)
                if fired:
                    active_ids = sorted([t.id for t in tracks.tracks.values()
                                         if t.qualified and count-t.last_frame <= tracks.max_miss])
                    ev = {'timestamp_seconds': round(timestamp, 3),
                          'gesture': 'B', 'track_ids': active_ids}
                    alerts.append(ev)
                    print(f'[ALERT] t={timestamp:.2f}s | gesture B | tracks={active_ids}')
                if annotated_path or show:
                    h, w = frame.shape[:2]
                    if annotated_path and writer is None:
                        target = Path(annotated_path)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        writer = cv2.VideoWriter(str(target),
                                                 cv2.VideoWriter_fourcc(*'mp4v'), fps, (w,h))
                        if not writer.isOpened():
                            raise OSError(f'Gagal membuka output video: {target}')
                    status = ('ALERT' if gate.event_active else
                              'B QUALIFIED' if qualified else 'NO ALERT')
                    cv2.putText(frame,
                                f'{mode.upper()} | {timestamp:.2f}s | {status} | Events: {len(alerts)} | hands: {len(candidates)}',
                                (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0,255,255), 2)
                    if writer:
                        writer.write(frame)
                    if show:
                        cv2.imshow('US-19 video CCTV detection', frame)
                        if cv2.waitKey(1) & 0xFF == ord('q'):
                            count += 1
                            break
                count += 1
                if progress_every and count % progress_every == 0:
                    print(f'[PROGRESS] {count} frames | {timestamp:.1f}s | accepted={detections} | alerts={len(alerts)}')
    finally:
        cap.release()
        if writer:
            writer.release()
        if show:
            cv2.destroyAllWindows()
    return {'video': str(video_path), 'mode': mode, 'fps': round(fps, 3),
            'processed_frames': count, 'duration_seconds': round(count/fps, 3),
            'scan': scan, 'rotations': list(rotations), 'threshold_B': threshold if mode == 'ml' else None,
            'frames_with_candidates': frames_hands, 'raw_landmarks': raw,
            'rejected_by_basic_quality': rejected, 'accepted_hand_candidates': detections,
            'qualified_frames': qualified_frames,
            'alert_count': len(alerts), 'alerts': alerts,
            'notes': 'Raw/accepted adalah kandidat MediaPipe, tidak menjamin objek benar-benar tangan.'}


def parse_roi(value):
    if not value:
        return None
    try:
        parts = tuple(int(s.strip()) for s in value.split(','))
    except ValueError as exc:
        raise ValueError('Format ROI: x,y,width,height') from exc
    if len(parts) != 4:
        raise ValueError('Format ROI: x,y,width,height')
    return parts


def main():
    p = argparse.ArgumentParser(description='US-19: video CCTV B detector versi 2')
    p.add_argument('video')
    p.add_argument('--mode', choices=['ml', 'heuristic'], default='ml')
    p.add_argument('--model', default='hand_sign_b_model_v2.joblib')
    p.add_argument('--expected-alerts', type=int, default=None)
    p.add_argument('--annotated', default='')
    p.add_argument('--report', default='')
    p.add_argument('--scan', choices=['global', 'tiled', 'hybrid'], default='tiled')
    p.add_argument('--rotations', default='0,90')
    p.add_argument('--upscale', type=float, default=1.5)
    p.add_argument('--min-bbox-px', type=float, default=18)
    p.add_argument('--min-palm-px', type=float, default=7)
    p.add_argument('--max-hands', type=int, default=2)
    p.add_argument('--threshold', type=float, default=None)
    p.add_argument('--roi', default='', help='Opsional x,y,width,height di frame asli')
    p.add_argument('--draw-all', action='store_true', help='Gambar juga kandidat NOT_B untuk debugging')
    p.add_argument('--flip', action='store_true')
    p.add_argument('--show', action='store_true')
    p.add_argument('--progress-every', type=int, default=100)
    args = p.parse_args()
    try:
        res = process_video(args.video, mode=args.mode, model_path=args.model,
                            annotated_path=args.annotated or None, flip=args.flip, show=args.show,
                            max_hands=args.max_hands, scan=args.scan,
                            rotations=tuple(int(t) for t in args.rotations.split(',')),
                            upscale=args.upscale, min_bbox_px=args.min_bbox_px,
                            min_palm_px=args.min_palm_px, threshold=args.threshold,
                            roi=parse_roi(args.roi), draw_all=args.draw_all,
                            progress_every=args.progress_every)
        if args.expected_alerts is not None:
            res['expected_alerts'] = args.expected_alerts
            res['passed'] = res['alert_count'] == args.expected_alerts
            print('PASS' if res['passed'] else 'FAIL')
        output = json.dumps(res, indent=2, ensure_ascii=False)
        print(output)
        if args.report:
            target = Path(args.report)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(output+'\n', encoding='utf-8')
        return 1 if res.get('passed') is False else 0
    except (ValueError, OSError, RuntimeError) as exc:
        p.exit(2, f'ERROR: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
