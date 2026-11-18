"""Fitur landmark SIBI untuk model CCTV.

Skema dataset lama dipertahankan: label, f0..f62.
Transformasi versi 2: wrist-relative, palm-width normalized, lalu rotasi/mirror
ke orientasi kanonis. Training dan inferensi HARUS menggunakan versi yang sama.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

FEATURE_COUNT = 63
FEATURE_VERSION = "cctv_canonical_v1"


def canonicalize_features(features: Sequence[float]) -> list[float] | None:
    """Normalisasi orientasi agar tangan miring/tangan kiri/kanan lebih seragam."""
    pts = np.asarray(features, dtype=np.float64)
    if pts.size != FEATURE_COUNT or not np.isfinite(pts).all():
        return None
    pts = pts.reshape(21, 3).copy()
    pts -= pts[0]
    direction = pts[9, :2]
    if np.linalg.norm(direction) < 0.05:
        return None
    angle = -math.pi / 2 - math.atan2(float(direction[1]), float(direction[0]))
    c, s = math.cos(angle), math.sin(angle)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    pts[:, :2] = pts[:, :2] @ rot.T
    # Setelah jari tengah mengarah ke atas, index MCP selalu di kiri pinky MCP.
    if pts[5, 0] > pts[17, 0]:
        pts[:, 0] *= -1
    return pts.flatten().astype(np.float32).tolist()


def extract_features(landmarks, width: int, height: int) -> list[float] | None:
    """21 landmark MediaPipe -> 63 fitur kanonis (sama untuk webcam/CCTV)."""
    pts = np.array([[p.x * width, p.y * height, p.z * width]
                    for p in landmarks], dtype=np.float64)
    if pts.shape != (21, 3) or not np.isfinite(pts).all():
        return None
    palm_width = float(np.linalg.norm(pts[5] - pts[17]))
    if palm_width < 1.0:
        return None
    normalized = (pts - pts[0]) / palm_width
    return canonicalize_features(normalized.flatten())


def landmarks_quality(landmarks, width: int, height: int,
                      min_bbox_px: float = 18.0, min_palm_px: float = 7.0):
    """Filter kualitas dasar; BUKAN verifikasi visual bahwa objek benar-benar tangan."""
    pts = np.array([[p.x, p.y, p.z] for p in landmarks], dtype=np.float64)
    if pts.shape != (21, 3) or not np.isfinite(pts).all():
        return False, "invalid_landmarks", None
    if np.any(pts[:, :2] < -0.05) or np.any(pts[:, :2] > 1.05):
        return False, "outside_frame", None
    xy = pts[:, :2] * np.array([width, height])
    x_min, y_min = np.min(xy, axis=0)
    x_max, y_max = np.max(xy, axis=0)
    bw, bh = float(x_max - x_min), float(y_max - y_min)
    bbox = (max(0, float(x_min)), max(0, float(y_min)),
            min(float(width), float(x_max)), min(float(height), float(y_max)))
    if max(bw, bh) < min_bbox_px or min(bw, bh) < min_bbox_px * 0.35:
        return False, "too_small_bbox", bbox
    palm = float(np.linalg.norm((pts[5, :2] - pts[17, :2]) * np.array([width, height])))
    if palm < min_palm_px:
        return False, "too_small_palm", bbox
    return True, "ok", bbox
