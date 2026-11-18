# SAFE SPACE US-19 — Automated Evaluation V4

Paket ini **tidak mengubah `cctv_v4.py`**. Ini menguji event JSON hasil inferensi V4 terhadap anotasi interval ground truth secara satu-ke-satu. Tidak ada trigger alert berdasarkan timestamp/person ID dalam model deteksi.

## 1. Salin file

Salin `evaluate_v4.py`, `test_evaluate_v4.py`, dan `annotations_v4.json` ke folder root `safe-space-hand_detection`. File `contoh_hasil_testing_v4.json` disediakan untuk simulasi, bukan pengganti `hasil_testing.json` asli.

## 2. Jalankan detektor V4 seperti biasa

```powershell
python cctv_v4.py "samples/Testing video FR-14 US-19.mp4" --show --output hasil_testing.mp4 --report hasil_testing.json
```

## 3. Jalankan evaluator (tanpa memproses ulang video)

```powershell
python evaluate_v4.py --annotations annotations_v4.json --detections hasil_testing.json --report evaluation_v4.json
```

## 4. Jalankan pytest

```powershell
python -m pip install pytest
python -m pytest -v test_evaluate_v4.py
```

## Interval: penting!

Tiga interval dalam `annotations_v4.json` merupakan **jendela contoh ±0,25 detik dari timestamp event yang dikonfirmasi benar oleh pengguna**: sekitar 3,272; 9,082; 13,823. Ini **belum** anotasi lengkap awal/akhir gerakan berdasarkan video. Sebaiknya buka video dan edit `start`/`end` sesuai awal dan akhir gesture yang terlihat. Nilai `person_id`/`hand` dipakai untuk memverifikasi asosiasi tracking; jika ID berubah, cek ulang dan gunakan `--identity-mode ignore` hanya untuk evaluasi waktu secara terpisah.

Default `full_video_reviewed: false` sengaja dipasang agar script **tidak mengklaim precision dan PASS/FAIL final** dari video yang belum dianotasi tuntas. Tiga event yang cocok akan menghasilkan `NEEDS_FULL_VIDEO_REVIEW`, `TP=3`, `FN=0` pada interval yang diberikan, `FP=null`, dan `precision=null`.

**Setelah kamu menonton seluruh video dan menandai SEMUA interval gesture B** (termasuk yang tidak terdeteksi), ubah:

```json
"coverage": {"full_video_reviewed": true}
```

Baru script memberikan `PASS` jika setiap interval memiliki satu event yang cocok **dan tidak ada event di luar interval**. Jika terdapat event ekstra atau interval terlewat, hasil `FAIL`. Untuk cakupan lengkap, precision=TP/(TP+FP), recall=TP/(TP+FN), F1 harmonic mean. Setiap interval dapat dipasangkan maksimal satu event; satu event tidak dapat meng-cover dua interval. Gunakan `--tolerance 0.25` untuk toleransi ±0,25 dtk; jangan memperlebar toleransi hanya agar tes PASS.

**Catatan interpretasi:** Semua ini validasi pada video sumber yang sama, tidak mengukur generalisasi ke kamera/aktor lain. Status `verified: false` dalam detektor tetap berarti kandidat perlu review manusia; laporan otomatis mengevaluasi kecocokan dengan ground truth, bukan mengubah status detector.

## Opsi

```powershell
python evaluate_v4.py --annotations annotations_v4.json --detections hasil_testing.json --tolerance 0.25 --identity-mode strict --report evaluation_v4.json
```

- `--identity-mode strict`: cocokkan ID dan sisi tangan jika keduanya tersedia di interval.
- `--identity-mode ignore`: hanya cocokkan waktu untuk mendiagnosis ID tracking yang tidak stabil.
- `--tolerance`: toleransi deteksi di tepi interval.
- Laporan menyertakan event cocok, anotasi tidak terdeteksi, event ekstra/belum ditinjau, precision/recall/F1 jika cakupan lengkap.
- Kode keluar dengan status 1 untuk hasil FAIL dengan cakupan lengkap (cocok untuk CI).
