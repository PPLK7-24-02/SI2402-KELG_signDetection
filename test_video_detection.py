"""Pytest otomatis video yang sudah di-ground-truth.

Edit video_cases.json terlebih dahulu; jangan mengisi expected_alerts
berdasarkan jumlah alarm aktual (itu bukan oracle pengujian).
"""
import json
from pathlib import Path

import pytest

from video_detection import process_video, parse_roi

ROOT = Path(__file__).resolve().parent
CASES_PATH = ROOT / 'video_cases.json'
CASES = json.loads(CASES_PATH.read_text(encoding='utf-8'))['cases']


@pytest.mark.parametrize('case', CASES, ids=lambda x: x['id'])
def test_video_case(case):
    video = ROOT / case['video']
    if not video.is_file():
        pytest.skip(f'Belum ada video: {video}')
    result = process_video(
        video, mode=case.get('mode', 'ml'),
        model_path=ROOT / case.get('model', 'hand_sign_b_model_v2.joblib'),
        scan=case.get('scan', 'tiled'),
        rotations=tuple(case.get('rotations', [0,90])),
        roi=parse_roi(case.get('roi', '')),
        progress_every=0)
    assert result['alert_count'] == case['expected_alerts'], (
        f"{case['id']} | expected={case['expected_alerts']} "
        f"actual={result['alert_count']} | detail={result['alerts']}")
