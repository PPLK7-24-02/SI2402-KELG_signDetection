"""Latih model B vs NOT_B menggunakan fitur kanonis (CSV lama tetap kompatibel).

Contoh:
  python train_model.py --dataset hand_sign_dataset_v2.csv --model hand_sign_b_model_v2.joblib

PENTING: model dilatih hanya jika ada DUA kelas (B dan NOT_B).
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from cctv_features import canonicalize_features, FEATURE_VERSION
from dataset_utils import read_data


def load_training_data(dataset):
    data, skipped = read_data(dataset)
    X, y, groups = [], [], []
    for r in data:
        feat = canonicalize_features(r['features'])
        if feat is None:
            skipped += 1
            continue
        X.append(feat)
        y.append(r['label'])
        groups.append(r['source_id'])
    return np.asarray(X, dtype=np.float32), np.asarray(y), np.asarray(groups), skipped


def _split(X, y, groups, test_size, seed):
    all_classes = set(y)
    # Gunakan kelompok sumber berbeda (video/sesi) kalau memungkinkan.
    if len(set(groups)) >= 4:
        for random_seed in range(seed, seed + 30):
            for tr, te in GroupShuffleSplit(n_splits=1, test_size=test_size,
                                            random_state=random_seed).split(X, y, groups):
                if set(y[tr]) == all_classes and set(y[te]) == all_classes and min(
                    Counter(y[tr]).values()) >= 2:
                    return tr, te, 'group_by_source'
    tr, te = train_test_split(np.arange(len(y)), test_size=test_size,
                              random_state=seed, stratify=y)
    return tr, te, 'stratified_rows_LEAKAGE_RISK'


def train(dataset, output, threshold=0.85, min_per_class=30, test_size=0.20, seed=42,
          report_path=None):
    X, y, groups, skipped = load_training_data(dataset)
    counts = Counter(y.tolist())
    print(f"Dataset: {dataset} | valid={len(y)} | B={counts['B']} | NOT_B={counts['NOT_B']} | skipped={skipped}")
    if min(counts['B'], counts['NOT_B']) < min_per_class:
        raise ValueError(
            f"Data belum cukup: B={counts['B']}, NOT_B={counts['NOT_B']}. "
            f"Butuh minimal {min_per_class} per kelas. Tidak membuat model palsu.")
    if not 0 < threshold <= 1 or not 0 < test_size < 0.5:
        raise ValueError("threshold harus (0,1] dan test_size (0,0.5)")
    tr, te, split_strategy = _split(X, y, groups, test_size, seed)
    clf = RandomForestClassifier(
        n_estimators=400, min_samples_leaf=2, class_weight="balanced_subsample",
        random_state=seed, n_jobs=-1)
    clf.fit(X[tr], y[tr])
    b_idx = list(clf.classes_).index("B")
    prob = clf.predict_proba(X[te])[:, b_idx]
    pred = np.where(prob >= threshold, 'B', 'NOT_B')
    report = classification_report(y[te], pred, labels=['B', 'NOT_B'],
                                   output_dict=True, zero_division=0)
    conf = confusion_matrix(y[te], pred, labels=['B', 'NOT_B']).tolist()
    metrics = {
        'dataset': str(dataset), 'feature_version': FEATURE_VERSION,
        'threshold': threshold, 'counts': dict(counts), 'train_samples': len(tr),
        'test_samples': len(te), 'split_strategy': split_strategy,
        'accuracy': float(accuracy_score(y[te], pred)),
        'classification_report': report, 'confusion_matrix_B_NOT_B': conf,
        'warning': ('Hasil evaluasi optimistis: frame terkait dapat bocor antar split. '
                    'Gunakan video dari orang/sesi yang berbeda untuk final acceptance test.'
                    if split_strategy.startswith('stratified') else
                    'Sumber video/sesi dipisahkan saat evaluasi; tetap perlu test pada CCTV baru.')
    }
    bundle = {'model': clf, 'feature_version': FEATURE_VERSION,
              'threshold': threshold, 'training_info': metrics}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output)
    print(f"SPLIT: {split_strategy}")
    print(f"Accuracy: {metrics['accuracy']:.1%}")
    print("Confusion matrix [B, NOT_B]:", conf)
    print(classification_report(y[te], pred, labels=['B', 'NOT_B'], zero_division=0))
    print(metrics['warning'])
    print(f"MODEL: {output}")
    if report_path:
        Path(report_path).write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding='utf-8')
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='hand_sign_dataset_v2.csv')
    p.add_argument('--model', default='hand_sign_b_model_v2.joblib')
    p.add_argument('--threshold', type=float, default=0.85)
    p.add_argument('--min-per-class', type=int, default=30)
    p.add_argument('--test-size', type=float, default=0.20)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--report', default='training_report_v2.json')
    args = p.parse_args()
    try:
        train(args.dataset, args.model, args.threshold, args.min_per_class,
              args.test_size, args.seed, args.report)
    except (OSError, ValueError) as e:
        p.exit(2, f"ERROR: {e}\n")


if __name__ == '__main__':
    main()
