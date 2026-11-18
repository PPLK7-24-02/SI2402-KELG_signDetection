"""Tambah contoh B/NOT_B dari MP4 CCTV dengan supervisi manusia.

MANUAL (disarankan): pada jendela video tekan B (gesture benar) atau N
(gesture salah / landmark palsu di tubuh), lalu pilih ROI dan konfirmasi.

NEGATIVE: hanya dari interval yang DIPASTIKAN tak mengandung gesture B;
semua deteksi tangan pada interval diberi label NOT_B.
"""
import argparse
from pathlib import Path

import cv2

from cctv_features import extract_features
from cctv_scanner import HandScanner
from dataset_utils import append_data, ensure_dataset


def _safe_frame(cap, idx):
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    return frame if ok else None


def _fit(frame, max_width=1150, max_height=740):
    h, w = frame.shape[:2]
    s = min(1.0, max_width / w, max_height / h)
    if s < 1:
        return cv2.resize(frame, (round(w * s), round(h * s))), s
    return frame.copy(), 1.0


def _label_selected_roi(frame, mode, scanner):
    shown, scale = _fit(frame)
    window = "Pilih TANGAN / landmark PALSU (ENTER=OK; C=batal)"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    x, y, w, h = map(int, cv2.selectROI(window, shown, fromCenter=False, showCrosshair=True))
    cv2.destroyWindow(window)
    if w <= 0 or h <= 0:
        return None
    ox, oy = max(0, int(x / scale)), max(0, int(y / scale))
    ow, oh = min(frame.shape[1] - ox, int(w / scale)), min(frame.shape[0] - oy, int(h / scale))
    if ow <= 0 or oh <= 0:
        return None
    crop = frame[oy:oy + oh, ox:ox + ow]
    found = scanner.scan_frame(crop)
    if not found:
        print("  MediaPipe tidak menemukan landmark dalam ROI. Pilih ROI lebih lebar / coba frame lain.")
        return None
    # Pada ROI ketat seharusnya satu tangan. Bila multi: konfirmasi per-candidate.
    for cand in found:
        features = extract_features(cand.landmarks, crop.shape[1], crop.shape[0])
        if features is None:
            continue
        preview = crop.copy()
        pts = [(int(p.x * ow), int(p.y * oh)) for p in cand.landmarks]
        for a, b in [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
                     (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),
                     (15,16),(13,17),(0,17),(17,18),(18,19),(19,20)]:
            cv2.line(preview, pts[a], pts[b], (0, 255, 0), 2)
        for point in pts:
            cv2.circle(preview, point, 3, (0, 0, 255), -1)
        view, _ = _fit(preview, 900, 600)
        cv2.putText(view, f"LABEL {mode}: Y = SIMPAN, selain Y = lewati",
                    (8, max(22, view.shape[0] - 12)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.50, (0, 255, 255), 2)
        cv2.imshow("Verifikasi landmark (Y=save)", view)
        choice = cv2.waitKey(0) & 0xFF
        cv2.destroyWindow("Verifikasi landmark (Y=save)")
        if choice == ord('y'):
            return features
    return None


def collect_manual(cap, scanner, dataset, source, fps, start, end, step):
    frame_idx = int(start * fps)
    final_idx = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1, int(end * fps))
    saved = 0
    print("TOMBOL: B=pilih tangan gesture B | N=pilih NOT_B atau landmark palsu | D/SPACE=next | A=back | Q=exit")
    while frame_idx <= final_idx:
        frame = _safe_frame(cap, frame_idx)
        if frame is None:
            break
        view, _ = _fit(frame)
        cv2.putText(view, f"t={frame_idx/fps:.2f}s | B=B benar | N=NOT_B | SPACE=skip | A=back | Q=quit",
                    (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.imshow("US19: ANOTASI MANUAL VIDEO", view)
        key = cv2.waitKey(0) & 0xFF
        if key == ord('q'):
            break
        if key == ord('a'):
            frame_idx = max(0, frame_idx - step)
            continue
        if key in (ord('b'), ord('n')):
            label = 'B' if key == ord('b') else 'NOT_B'
            features = _label_selected_roi(frame, label, scanner)
            if features is not None:
                append_data(dataset, [(label, features, source, round(frame_idx / fps, 3), 'roi_confirmed')])
                saved += 1
                print(f"  SIMPAN #{saved}: {label} | t={frame_idx/fps:.2f}s | {source}")
            # tetap di frame sama supaya dapat mengambil tangan lain.
            continue
        frame_idx += step
    cv2.destroyAllWindows()
    return saved


def collect_negative(cap, scanner, dataset, source, fps, start, end, step, max_samples):
    start_frame = max(0, int(start * fps))
    end_frame = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), int(end * fps))
    records = []
    for index in range(start_frame, end_frame, step):
        frame = _safe_frame(cap, index)
        if frame is None:
            break
        candidates = scanner.scan_frame(frame)
        for cand in candidates:
            feature = extract_features(cand.landmarks, frame.shape[1], frame.shape[0])
            if feature is not None:
                records.append(('NOT_B', feature, source, round(index / fps, 3), 'verified_negative_interval'))
                if len(records) >= max_samples:
                    break
        if index % (step * 15) == 0:
            print(f"t={index/fps:.1f}s | calon NOT_B={len(records)}")
        if len(records) >= max_samples:
            break
    append_data(dataset, records)
    return len(records)


def main():
    p = argparse.ArgumentParser(description='Ambil fitur B/NOT_B dari CCTV MP4')
    p.add_argument('video')
    p.add_argument('--dataset', default='hand_sign_dataset_v2.csv')
    p.add_argument('--legacy', default='hand_sign_dataset.csv')
    p.add_argument('--mode', choices=['manual', 'negative'], default='manual')
    p.add_argument('--start', type=float, default=0)
    p.add_argument('--end', type=float, default=None)
    p.add_argument('--step-frames', type=int, default=10)
    p.add_argument('--source-id', default='')
    p.add_argument('--scan', choices=['global', 'tiled', 'hybrid'], default='tiled')
    p.add_argument('--rotations', default='0,90')
    p.add_argument('--upscale', type=float, default=1.5)
    p.add_argument('--max-samples', type=int, default=400)
    p.add_argument('--confirm-no-b', action='store_true',
                   help='WAJIB pada negative: Anda sudah memverifikasi interval tidak ada gesture B')
    args = p.parse_args()
    if args.step_frames < 1 or args.start < 0:
        p.error('--step-frames >=1 dan --start >=0')
    if args.mode == 'negative' and not args.confirm_no_b:
        p.error('Mode negative memerlukan --confirm-no-b setelah memverifikasi video/interval')
    video = Path(args.video)
    if not video.is_file():
        p.error(f'Video tidak ditemukan: {video}')
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        p.error(f'Video tidak dapat dibaca: {video}')
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            p.error('FPS video tidak valid')
        video_end = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
        end = min(video_end, args.end if args.end is not None else video_end)
        if end <= args.start:
            p.error('--end harus lebih besar dari --start')
        imported = ensure_dataset(args.dataset, args.legacy)
        if imported:
            print(f'{imported} sampel dataset lama sudah disalin ke {args.dataset}; file lama tetap aman.')
        rotations = tuple(int(i.strip()) for i in args.rotations.split(','))
        source = args.source_id or video.stem
        # Mode manual: scanner memproses ROI ketat, jadi cukup 'global'.
        scan_mode = 'global' if args.mode == 'manual' else args.scan
        with HandScanner(scan=scan_mode, rotations=rotations,
                         upscale=args.upscale) as scanner:
            if args.mode == 'manual':
                n = collect_manual(cap, scanner, args.dataset, source, fps,
                                   args.start, end, args.step_frames)
            else:
                n = collect_negative(cap, scanner, args.dataset, source, fps,
                                     args.start, end, args.step_frames, args.max_samples)
        print(f'SELESAI: menambahkan {n} sampel ke {args.dataset}')
        return 0
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    raise SystemExit(main())
