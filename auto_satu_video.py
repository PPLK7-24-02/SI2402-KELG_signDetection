"""US-19: satu video -> pseudo-label otomatis -> train RF -> hasil_testing.mp4.

PERINGATAN: Pseudo-label = tebakan berbasis aturan geometri, bukan anotasi
terverifikasi. Video yang sama untuk training/testing hanya demo pipeline,
bukan evaluasi akurasi yang independen.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from cctv_features import extract_features, canonicalize_features
from cctv_scanner import HandScanner
from dataset_utils import HEADER, FEATURE_FIELDS, read_data
from train_model import train
from video_detection import process_video


def _angle(a, b, c):
    ba, bc = a - b, c - b
    denom = float(np.linalg.norm(ba) * np.linalg.norm(bc))
    if denom < 1e-7:
        return 0.0
    return math.degrees(math.acos(float(np.clip(np.dot(ba, bc) / denom, -1, 1))))


def count_extended_fingers(landmarks, width, height):
    """Hitung jari selain ibu jari yang tampak lurus, untuk label *lemah*."""
    points = np.array([[p.x * width, p.y * height] for p in landmarks], dtype=float)
    count = 0
    for mcp, pip, dip, tip in ((5,6,7,8), (9,10,11,12), (13,14,15,16), (17,18,19,20)):
        if (_angle(points[mcp], points[pip], points[dip]) >= 148
                and _angle(points[pip], points[dip], points[tip]) >= 148
                and np.linalg.norm(points[tip] - points[0]) >
                np.linalg.norm(points[pip] - points[0]) * 1.03):
            count += 1
    palm = np.linalg.norm(points[5] - points[17])
    if palm < 1.0:
        return count, False
    thumb_folded = (np.linalg.norm(points[4] - points[5]) < palm * 0.85 or
                    np.linalg.norm(points[4] - points[9]) < palm * 0.85)
    tips_together = all(np.linalg.norm(points[a] - points[b]) < palm * 0.65
                        for a, b in ((8,12), (12,16), (16,20)))
    likely_b = count == 4 and thumb_folded and tips_together
    return count, likely_b


def seed_from_existing(root: Path):
    """Ambil label CSV yang sudah ada; prioritaskan V2 agar tidak menduplikasi B."""
    for name in ('hand_sign_dataset_v2.csv', 'hand_sign_dataset.csv'):
        path = root / name
        if path.is_file():
            rows, skipped = read_data(path)
            print(f'[SEED] {name}: {len(rows)} data berlabel; skipped={skipped}')
            return [(r['label'], canonicalize_features(r['features']),
                     f"seed_{r['source_id']}", r['time_seconds'], 'existing_label')
                    for r in rows if canonicalize_features(r['features']) is not None]
    print('[SEED] Tidak ada CSV B/NOT_B lama. Akan mencoba pseudo-label dari video saja.')
    return []


def mine_pseudo_labels(video: Path, *, scan, rotations, upscale,
                       train_max_frames=120, max_per_class=250):
    """Scan tanpa ROI/interval. Label hanya kandidat B/NOT_B dengan aturan ketat.

    Tidak ada klaim bahwa label benar. Kandidat yang tidak meyakinkan dibuang,
    bukan otomatis dianggap NOT_B.
    """
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f'Video tidak dapat dibuka: {video}')
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or total <= 0:
        cap.release()
        raise ValueError('FPS atau jumlah frame video tidak valid')
    chosen = np.unique(np.linspace(0, total - 1,
                                   min(train_max_frames, total), dtype=int))
    records = []
    counts = Counter()
    seen_features = {'B': [], 'NOT_B': []}
    print(f'[EKSTRAK] {len(chosen)} dari {total} frame, tanpa memilih ROI manual.')
    try:
        with HandScanner(scan=scan, rotations=rotations, upscale=upscale) as scanner:
            for i, frame_idx in enumerate(chosen, 1):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
                ok, frame = cap.read()
                if not ok:
                    continue
                h, w = frame.shape[:2]
                for cand in scanner.scan_frame(frame):
                    feat = extract_features(cand.landmarks, w, h)
                    if feat is None:
                        continue
                    straight_count, likely_b = count_extended_fingers(cand.landmarks, w, h)
                    if likely_b:
                        label = 'B'
                    elif straight_count <= 2:
                        label = 'NOT_B'
                    else:
                        continue  # contoh ambigu, tidak dipaksakan label
                    if counts[label] >= max_per_class:
                        continue
                    vec = np.asarray(feat, dtype=np.float32)
                    # Deduplikasi kasar: cegah frame yang identik menggelembungkan data.
                    if any(np.linalg.norm(vec - other) < 0.12
                           for other in seen_features[label]):
                        continue
                    seen_features[label].append(vec)
                    records.append((label, feat, f'auto_{video.stem}',
                                    round(frame_idx / fps, 4),
                                    f'pseudo_geometry_{straight_count}_straight'))
                    counts[label] += 1
                if i % 15 == 0 or i == len(chosen):
                    print(f'[EKSTRAK] {i}/{len(chosen)} | pseudo_B={counts["B"]} '
                          f'| pseudo_NOT_B={counts["NOT_B"]}', flush=True)
    finally:
        cap.release()
    return records, counts


def write_csv(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=HEADER)
        writer.writeheader()
        for label, feat, source, timestamp, capture in records:
            writer.writerow({'label': label,
                             **{k: f'{float(v):.9g}' for k, v in zip(FEATURE_FIELDS, feat)},
                             'source_id': source, 'time_seconds': timestamp,
                             'capture_type': capture})
    return path


def run(args):
    video = Path(args.video).resolve()
    if not video.is_file():
        raise FileNotFoundError(f'File video tidak ditemukan: {video}')
    if args.train_max_frames < 1 or args.max_per_class < 1 or args.upscale < 1:
        raise ValueError('train-max-frames, max-per-class, dan upscale harus positif')
    rotations = tuple(int(r) for r in args.rotations.split(','))
    base = Path.cwd()
    output = Path(args.output).resolve()
    dataset = base / 'hand_sign_dataset_auto_video.csv'
    model_path = base / 'hand_sign_b_model_auto.joblib'
    report_path = base / 'hasil_testing.json'
    training_report_path = base / 'training_report_auto.json'

    print('\n=== 1/3 KOLEKSI PSEUDO-LABEL ===', flush=True)
    seed = seed_from_existing(base)
    extracted, pseudo_counts = mine_pseudo_labels(
        video, scan=args.scan, rotations=rotations, upscale=args.upscale,
        train_max_frames=args.train_max_frames, max_per_class=args.max_per_class)
    records = seed + extracted
    counts = Counter(r[0] for r in records)
    write_csv(dataset, records)
    print(f'[DATASET] {dataset.name}: B={counts["B"]}, NOT_B={counts["NOT_B"]}')

    print('\n=== 2/3 TRAINING ===', flush=True)
    trained = False
    training_issue = None
    if min(counts['B'], counts['NOT_B']) >= args.min_per_class:
        try:
            train(dataset, model_path, threshold=args.threshold,
                  min_per_class=args.min_per_class,
                  report_path=training_report_path)
            trained = True
        except (ValueError, OSError) as exc:
            training_issue = str(exc)
    else:
        training_issue = (f'Data pseudo-label belum cukup untuk training: '
                          f'B={counts["B"]}, NOT_B={counts["NOT_B"]}. '
                          f'Minimal {args.min_per_class} per kelas.')
    if not trained:
        print(f'[PERINGATAN] {training_issue}\n'
              '[FALLBACK] Tetap membuat video dengan aturan geometri; '
              'BUKAN model ML baru.', flush=True)

    print('\n=== 3/3 AUTOMATED VIDEO TESTING ===', flush=True)
    result = process_video(video, mode='ml' if trained else 'heuristic',
                           model_path=model_path, annotated_path=output,
                           scan=args.scan, rotations=rotations, upscale=args.upscale,
                           threshold=args.threshold if trained else None,
                           progress_every=100)
    status = 'NOT_EVALUATED'
    if args.expected_alerts is not None:
        status = 'PASS' if result['alert_count'] == args.expected_alerts else 'FAIL'
    report = {
        'video_output': str(output),
        'same_video_for_training_and_test': True,
        'evaluation_notice': ('DEMO SAJA. Video digunakan untuk pseudo-training dan testing. '
                              'PASS/FAIL bukan ukuran akurasi yang independen.'),
        'pseudo_label_notice': ('Label otomatis berdasar aturan geometri MediaPipe; '
                                'belum diverifikasi manusia dan dapat salah.'),
        'training_mode': 'random_forest' if trained else 'heuristic_fallback_NO_NEW_ML',
        'training_issue': training_issue,
        'dataset': str(dataset),
        'model': str(model_path) if trained else None,
        'dataset_count': dict(counts),
        'pseudo_count': dict(pseudo_counts),
        'expected_alerts': args.expected_alerts,
        'test_status': status,
        'detection_result': result,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n',
                           encoding='utf-8')
    print(f'\n[SELESAI] Video : {output}\n'
          f'[SELESAI] Laporan: {report_path}\n'
          f'[HASIL] mode={report["training_mode"]}, alerts={result["alert_count"]}, '
          f'test={status}')
    if not trained:
        print('[CATATAN] Tidak cukup pseudo-label; video berhasil dibuat '
              'dengan heuristic fallback (bukan training ML).')
    return report


def cli():
    p = argparse.ArgumentParser(description='US-19: satu MP4 -> pseudo-train -> hasil_testing.mp4')
    p.add_argument('video', help='Path MP4 CCTV yang sama untuk demo training dan testing')
    p.add_argument('--output', default='hasil_testing.mp4')
    p.add_argument('--expected-alerts', type=int, default=None,
                   help='Jumlah event B berdasarkan pengecekan manusia; contoh 1')
    p.add_argument('--scan', choices=('global', 'tiled', 'hybrid'), default='tiled')
    p.add_argument('--rotations', default='0,90')
    p.add_argument('--upscale', type=float, default=1.5)
    p.add_argument('--train-max-frames', type=int, default=120,
                   help='Jumlah frame video yang digunakan untuk pseudo-label (default 120)')
    p.add_argument('--max-per-class', type=int, default=250)
    p.add_argument('--min-per-class', type=int, default=30)
    p.add_argument('--threshold', type=float, default=0.8)
    args = p.parse_args()
    try:
        run(args)
    except (OSError, ValueError, RuntimeError) as exc:
        p.exit(2, f'ERROR: {exc}\n')


if __name__ == '__main__':
    cli()
