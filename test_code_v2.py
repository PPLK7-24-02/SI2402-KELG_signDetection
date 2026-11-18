"""Unit dan integration test tanpa MediaPipe/video CCTV asli."""
from pathlib import Path
import csv
from types import SimpleNamespace

import cv2
import joblib
import numpy as np
import pytest

import video_detection as vd
from anti_spam import CameraAntiSpam
from cctv_features import canonicalize_features, extract_features, FEATURE_VERSION
from dataset_utils import ensure_dataset, append_data, read_data
from train_model import train


def test_canonical_features_rotation_and_mirror():
    rng = np.random.default_rng(15)
    points = rng.uniform(-1, 1, (21, 3))
    points[0] = 0
    points[9] = [0.1, -1.5, 0.1]
    points[5] = [-0.5, -0.6, 0.02]
    points[17] = [0.5, -0.5, 0.01]
    a = canonicalize_features(points.reshape(-1))
    theta = 0.7
    mat = np.array([[np.cos(theta), -np.sin(theta)],
                    [np.sin(theta), np.cos(theta)]])
    rotated = points.copy()
    rotated[:, :2] = points[:, :2] @ mat.T
    b = canonicalize_features(rotated.reshape(-1))
    assert np.allclose(a, b, atol=1e-5)


def test_extract_features_works_with_landmarks():
    pts = [SimpleNamespace(x=0.3+i*.005, y=.6-i*.01, z=0) for i in range(21)]
    pts[5].x, pts[17].x = 0.30, 0.45
    pts[9].x, pts[9].y = 0.35, 0.35
    result = extract_features(pts, 1280, 720)
    assert result is not None and len(result) == 63


def _legacy_csv(path, count=40):
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['label'] + [f'f{i}' for i in range(63)])
        for i in range(count):
            pts = np.zeros((21, 3))
            pts[9, :] = [.1, -1.5, 0]
            pts[5, :] = [-.5, -.6, 0]
            pts[17, :] = [.5, -.6, 0]
            pts[8, :] = [.01 + .001*i, -.8, 0]
            writer.writerow(['B', *pts.flatten()])


def test_legacy_csv_import_keeps_data(tmp_path):
    legacy = tmp_path / 'old.csv'
    _legacy_csv(legacy, count=40)
    new = tmp_path / 'training_v2.csv'
    imported = ensure_dataset(new, legacy)
    assert imported == 40
    rows, skipped = read_data(new)
    assert skipped == 0 and len(rows) == 40
    assert {r['label'] for r in rows} == {'B'}
    append_data(new, [('NOT_B', [0.01]*63, 'negative_cam2', 1.0, 'roi_confirmed')])
    assert len(read_data(new)[0]) == 41


def test_training_refuses_one_class(tmp_path):
    legacy = tmp_path / 'old.csv'
    _legacy_csv(legacy)
    p = tmp_path / 'out.joblib'
    with pytest.raises(ValueError, match='Data belum cukup'):
        train(legacy, p)
    assert not p.exists()


def test_training_with_real_two_class_format(tmp_path):
    csv_path = tmp_path / 'training.csv'
    ensure_dataset(csv_path)
    rng = np.random.default_rng(30)
    for label, shift in [('B', 0.1), ('NOT_B', 2.8)]:
        records = []
        for i in range(60):
            p = rng.normal(shift, .1, size=(21, 3))
            p[0, :] = 0
            p[9, :2] = [.2, -2.0]
            p[5, 0] = -.7
            p[17, 0] = .7
            # Skema data sintetis hanya memvalidasi trainer, bukan performa CCTV.
            records.append((label, p.reshape(-1), f'{label}_session_{i%5}', i, 'synthetic_test'))
        append_data(csv_path, records)
    model_path = tmp_path / 'model.joblib'
    metrics = train(csv_path, model_path, min_per_class=30)
    bundle = joblib.load(model_path)
    assert bundle['feature_version'] == FEATURE_VERSION
    assert set(bundle['model'].classes_) == {'B', 'NOT_B'}
    assert metrics['test_samples'] > 0


def _fake_hand():
    pts = []
    for i in range(21):
        pts.append(SimpleNamespace(x=0.35+(i%5)*.04,
                                   y=0.30+(i//5)*.045, z=0.0))
    pts[0] = SimpleNamespace(x=.35,y=.55,z=0.0)
    pts[9] = SimpleNamespace(x=.42,y=.3,z=0.0)
    return pts


def test_video_flow_triggers_one_event(tmp_path, monkeypatch):
    # Buat MP4 3.5s + mock MediaPipe Hands. Uji timeline + anti-spam secara end-to-end.
    path = tmp_path / 'tiny.mp4'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 20, (128,96))
    assert writer.isOpened()
    for _ in range(80):
        writer.write(np.zeros((96,128,3), dtype=np.uint8))
    writer.release()

    class FakeModel:
        def predict_proba(self, x):
            return np.array([[.99, .01]])

    class FakeScanner:
        def __init__(self, *args, **kwargs):
            self.last_stats = {}
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return None
        def scan_frame(self, frame, roi=None):
            self.last_stats = {'raw_candidates': 1, 'rejected_quality': 0, 'accepted_candidates': 1}
            return [SimpleNamespace(landmarks=_fake_hand(), center=(50, 48),
                                    palm_pixels=22, bbox=(30,20,65,60))]

    monkeypatch.setattr(vd, 'HandScanner', FakeScanner)
    monkeypatch.setattr(vd, 'load_model', lambda *a, **k: (FakeModel(), 0, .85))
    res = vd.process_video(path, mode='ml', progress_every=0)
    assert res['alert_count'] == 1
    # 7 frame pemanasan (0.3s), baru 2 detik stabil.
    assert 2.2 <= res['alerts'][0]['timestamp_seconds'] <= 2.4


def test_video_flow_no_event_with_low_score(tmp_path, monkeypatch):
    path = tmp_path / 'tiny.mp4'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 20, (128,96))
    assert writer.isOpened()
    for _ in range(65):
        writer.write(np.zeros((96,128,3), dtype=np.uint8))
    writer.release()

    class LowScoreModel:
        def predict_proba(self, x):
            return np.array([[.05, .95]])

    class FakeScanner:
        def __init__(self, *args, **kwargs):
            self.last_stats = {}
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return None
        def scan_frame(self, frame, roi=None):
            self.last_stats = {'raw_candidates': 1, 'rejected_quality': 0, 'accepted_candidates': 1}
            return [SimpleNamespace(landmarks=_fake_hand(), center=(50, 48),
                                    palm_pixels=22, bbox=(30,20,65,60))]

    monkeypatch.setattr(vd, 'HandScanner', FakeScanner)
    monkeypatch.setattr(vd, 'load_model', lambda *a, **k: (LowScoreModel(), 0, .85))
    res = vd.process_video(path, mode='ml', progress_every=0)
    assert res['alert_count'] == 0
