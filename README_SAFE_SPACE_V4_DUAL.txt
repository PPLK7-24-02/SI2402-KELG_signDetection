SAFE SPACE US-19 V4 — SATU PERINTAH, DUA SUMBER

FILE YANG DITAMBAHKAN:
- safe_space_v4_dual.py
- test_safe_space_v4_dual.py (opsional)

FILE YANG HARUS TETAP ADA DALAM FOLDER PROYEK:
- cctv_v4.py (baseline offline; JANGAN diganti)
- safe_space_1x_fixed.py (runner kamera yang sudah berfungsi; JANGAN diganti)
- samples/Testing video FR-14 US-19.mp4

MODE 1 — TESTING VIDEO (proses lengkap, kemudian otomatis playback 1x):
python safe_space_v4_dual.py --source "samples/Testing video FR-14 US-19.mp4" --show --output hasil_testing.mp4 --report hasil_testing.json

MODE 2 — KAMERA ASLI (langsung live):
python safe_space_v4_dual.py --source 0 --show --report hasil_kamera.json

MODE 3 — CCTV STREAM RTSP:
python safe_space_v4_dual.py --source "rtsp://alamat-stream-kamera" --show --report hasil_rtsp.json

PUTAR ULANG HASIL TANPA MEMPROSES AI:
python safe_space_v4_dual.py --source "samples/Testing video FR-14 US-19.mp4" --play-only --output hasil_testing.mp4 --report hasil_testing.json

HANYA PREPROCESS TANPA PLAYBACK:
python safe_space_v4_dual.py --source "samples/Testing video FR-14 US-19.mp4" --no-play

TEST LOGIKA SCRIPT:
python -m pytest -v test_safe_space_v4_dual.py

CATATAN:
- Video testing tidak melakukan inferensi live. V4 offline memproses video (dapat memakan waktu), lalu playback 1x. Ini menjaga deteksi lengkap tanpa kehilangan frame karena AI tertinggal. Sampling AI tetap mengikuti default V4 (--every 4), tetapi semua frame video disimpan.
- Mode kamera menggunakan safe_space_1x_fixed.py yang ada, bukan program AI terpisah. Jika sebelumnya sudah ditambah `pose.to('cuda:0')`, konfigurasi GPU itu tetap digunakan.
- Hasil kandidat gesture B perlu verifikasi manusia.
- Jika ingin menyimpan MP4 kamera langsung, tambahkan --save --output hasil_kamera.mp4; rekaman live tidak menjamin jumlah frame setara dengan waktu kamera.
- Output MP4/JSON yang sudah ada dapat tertimpa ketika preprocessing baru dijalankan; backup bila perlu.
