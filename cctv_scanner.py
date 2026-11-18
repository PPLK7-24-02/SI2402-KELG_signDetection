"""Pemindaian multi-skala untuk CCTV overhead, dan deduplikasi deteksi."""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import cv2
import numpy as np

from cctv_features import landmarks_quality


@dataclass
class HandCandidate:
    landmarks: list
    bbox: tuple[float, float, float, float]
    center: tuple[float, float]
    palm_pixels: float
    view: str


def _tiles(width: int, height: int, scan: str, roi=None):
    if roi is not None:
        x, y, w, h = roi
        if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > width or y + h > height:
            raise ValueError("ROI harus berupa x,y,w,h dan berada di dalam dimensi video")
        base = (int(x), int(y), int(w), int(h))
    else:
        base = (0, 0, width, height)
    x, y, w, h = base
    if scan == "global":
        yield base, "global"
        return
    if scan not in ("tiled", "hybrid"):
        raise ValueError("scan harus global, tiled, atau hybrid")
    if scan == "hybrid":
        yield base, "global"
    # 2x2 overlapping tiles: membantu ketika tangan tampak kecil di CCTV.
    tw = min(w, int(round(w * 0.62)))
    th = min(h, int(round(h * 0.62)))
    seen = set()
    for j, ty in enumerate((y, y + h - th)):
        for i, tx in enumerate((x, x + w - tw)):
            rect = (tx, ty, tw, th)
            if rect not in seen:
                seen.add(rect)
                yield rect, f"tile_{i}_{j}"


def _unrotate_xy(x, y, rotation):
    if rotation == 0:
        return x, y
    if rotation == 90:
        return y, 1 - x
    if rotation == 180:
        return 1 - x, 1 - y
    if rotation == 270:
        return 1 - y, x
    raise ValueError(f"rotasi tidak didukung: {rotation}")


def _rotate(img, rotation):
    if rotation == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if rotation == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if rotation == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = ix * iy
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0


class HandScanner:
    """MediaPipe Hands di view full-frame / tile (rotasi optional)."""

    def __init__(self, scan="tiled", rotations=(0,), max_hands=2,
                 detection_confidence=0.7, min_bbox_px=18, min_palm_px=7,
                 upscale=1.5):
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError("Install dulu: pip install mediapipe==0.10.21") from exc
        if not hasattr(mp, "solutions"):
            raise RuntimeError("MediaPipe harus menyediakan mp.solutions.hands; gunakan versi kompatibel, mis. 0.10.21")
        if max_hands < 1 or upscale < 1:
            raise ValueError("max_hands minimal 1 dan upscale minimal 1")
        if not rotations or any(r not in (0, 90, 180, 270) for r in rotations):
            raise ValueError("rotations hanya boleh dari 0,90,180,270")
        self.scan = scan
        self.rotations = tuple(rotations)
        self.max_hands = max_hands
        self.upscale = float(upscale)
        self.min_bbox_px = float(min_bbox_px)
        self.min_palm_px = float(min_palm_px)
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=True, max_num_hands=max_hands, model_complexity=1,
            min_detection_confidence=float(detection_confidence))
        self.last_stats = {}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def close(self):
        self._hands.close()

    def scan_frame(self, frame, roi=None):
        height, width = frame.shape[:2]
        candidates = []
        n_raw, n_rejected = 0, 0
        for (x0, y0, cw, ch), label in _tiles(width, height, self.scan, roi):
            crop = frame[y0:y0 + ch, x0:x0 + cw]
            if crop.size == 0:
                continue
            for rotation in self.rotations:
                rotated = _rotate(crop, rotation)
                if self.upscale > 1:
                    rotated = cv2.resize(rotated, None, fx=self.upscale, fy=self.upscale,
                                         interpolation=cv2.INTER_CUBIC)
                rotated_w = ch if rotation in (90, 270) else cw
                rgb = cv2.cvtColor(rotated, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                result = self._hands.process(rgb)
                if not result.multi_hand_landmarks:
                    continue
                for hands in result.multi_hand_landmarks:
                    n_raw += 1
                    landmarks = []
                    for p in hands.landmark:
                        u, v = _unrotate_xy(float(p.x), float(p.y), rotation)
                        # Kembalikan ke koordinat frame asli agar ROI/tile tidak mengubah skala fitur.
                        landmarks.append(SimpleNamespace(
                            x=(x0 + u * cw) / width,
                            y=(y0 + v * ch) / height,
                            z=float(p.z) * rotated_w / width,
                        ))
                    good, reason, bbox = landmarks_quality(
                        landmarks, width, height, self.min_bbox_px, self.min_palm_px)
                    if not good:
                        n_rejected += 1
                        continue
                    pts = np.asarray([[p.x * width, p.y * height] for p in landmarks])
                    center = tuple(np.mean(pts, axis=0).tolist())
                    palm = float(np.linalg.norm(pts[5] - pts[17]))
                    candidates.append(HandCandidate(landmarks, bbox, center, palm,
                                                    f"{label}/rot{rotation}"))
        # Jangan menghitung tangan yang sama berkali-kali dari tile atau rotasi berbeda.
        # Pilih kandidat dengan ukuran telapak yang lebih jelas saat ada duplikat.
        candidates.sort(key=lambda c: c.palm_pixels, reverse=True)
        distinct = []
        for cand in candidates:
            duplicate = False
            for old in distinct:
                dx = cand.center[0] - old.center[0]
                dy = cand.center[1] - old.center[1]
                radius = max(16, min(cand.palm_pixels, old.palm_pixels) * 0.65)
                if _iou(cand.bbox, old.bbox) > 0.30 or dx * dx + dy * dy < radius * radius:
                    duplicate = True
                    break
            if not duplicate:
                distinct.append(cand)
        self.last_stats = {"raw_candidates": n_raw,
                           "rejected_quality": n_rejected,
                           "accepted_candidates": len(distinct)}
        return distinct
