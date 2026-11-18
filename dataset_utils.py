"""Pembacaan dan penulisan CSV fitur: kompatibel dengan dataset lama 64 kolom."""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import numpy as np

FEATURE_FIELDS = [f"f{i}" for i in range(63)]
HEADER = ["label", *FEATURE_FIELDS, "source_id", "time_seconds", "capture_type"]
VALID_LABELS = {"B", "NOT_B"}


def read_data(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {path}")
    rows = []
    skipped = 0
    with path.open("r", newline="", encoding="utf-8-sig") as fp:
        reader = csv.DictReader(fp)
        if not reader.fieldnames or not set(["label", *FEATURE_FIELDS]).issubset(reader.fieldnames):
            raise ValueError(f"CSV tidak punya label dan f0..f62: {path}")
        for rec in reader:
            try:
                label = (rec.get("label") or "").strip()
                feat = np.asarray([float(rec[k]) for k in FEATURE_FIELDS], dtype=float)
                if label not in VALID_LABELS or not np.isfinite(feat).all():
                    raise ValueError("label/fitur invalid")
            except (ValueError, KeyError, TypeError):
                skipped += 1
                continue
            rows.append({"label": label, "features": feat.tolist(),
                         "source_id": (rec.get("source_id") or "legacy_unknown").strip(),
                         "time_seconds": rec.get("time_seconds", ""),
                         "capture_type": rec.get("capture_type", "legacy")})
    return rows, skipped


def ensure_dataset(dataset, legacy=None):
    """Buat CSV v2 dengan mengimpor 100 contoh B lama saat pertama dibuat."""
    dataset = Path(dataset)
    if dataset.is_file():
        with dataset.open("r", encoding="utf-8-sig", newline="") as fp:
            cols = (csv.DictReader(fp).fieldnames or [])
        if not set(HEADER).issubset(cols):
            raise ValueError("Dataset tujuan tidak memakai format v2. Pakai nama output baru, mis. hand_sign_dataset_v2.csv")
        return 0
    existing = []
    if legacy is not None and Path(legacy).is_file():
        existing, skipped = read_data(legacy)
        print(f"Import legacy {legacy}: {len(existing)} sampel, {skipped} dilewati")
    dataset.parent.mkdir(parents=True, exist_ok=True)
    with dataset.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=HEADER)
        writer.writeheader()
        for row in existing:
            writer.writerow(_as_record(row["label"], row["features"], "legacy_unknown", "", "legacy"))
    return len(existing)


def _as_record(label, features, source_id, time_seconds, capture_type):
    if label not in VALID_LABELS:
        raise ValueError("label harus B atau NOT_B")
    if len(features) != 63:
        raise ValueError("Sampel harus punya 63 fitur")
    return {"label": label,
            **{field: f"{float(val):.9g}" for field, val in zip(FEATURE_FIELDS, features)},
            "source_id": str(source_id),
            "time_seconds": time_seconds,
            "capture_type": capture_type}


def append_data(dataset, records):
    dataset = Path(dataset)
    records = list(records)
    if not records:
        return 0
    if not dataset.is_file():
        ensure_dataset(dataset)
    with dataset.open("a", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=HEADER)
        for item in records:
            writer.writerow(_as_record(*item))
    return len(records)


def describe_dataset(path):
    rows, skipped = read_data(path)
    counts = Counter(row["label"] for row in rows)
    sources = {row["source_id"] for row in rows}
    return rows, skipped, counts, sources
