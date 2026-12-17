"""Publish the latest genuine camera preview without opening another camera."""
from __future__ import annotations

import os
import queue
import re
import threading
import time
from pathlib import Path

import cv2
from dotenv import dotenv_values


class LiveFramePublisher:
    def __init__(self, root: Path, camera_id: str):
        root.mkdir(parents=True, exist_ok=True)
        self.target = root / f"{camera_id}.jpg"
        # One publisher process per camera ID.
        self.temp = root / f".{camera_id}.{os.getpid()}.tmp"
        self.frames = queue.Queue(maxsize=1)
        self.stop = threading.Event()
        self.next_frame = 0.0
        self.last_warning = 0.0
        self.worker = threading.Thread(
            target=self._run, name="safe-space-live-frame", daemon=True
        )
        self.worker.start()

    @classmethod
    def from_env(cls, kind):
        if kind != "camera":
            return None
        cfg = {
            **dotenv_values(Path(__file__).resolve().parent / ".env"),
            **os.environ,
        }
        directory = cfg.get("CCTV_LIVE_DIR") or ""
        camera_id = cfg.get("AI_CCTV_ID") or ""
        if not directory:
            print("[LIVE CCTV] Nonaktif: CCTV_LIVE_DIR belum diatur.", flush=True)
            return None
        root = Path(directory)
        if not root.is_absolute() or not re.fullmatch(r"[A-Za-z0-9_-]{1,30}", camera_id):
            print("[LIVE CCTV] Nonaktif: folder atau ID kamera tidak valid.", flush=True)
            return None
        try:
            client = cls(root, camera_id)
            print(f"[LIVE CCTV] Publisher aktif: {camera_id}", flush=True)
            return client
        except OSError:
            print("[LIVE CCTV] Folder frame tidak dapat digunakan.", flush=True)
            return None

    def publish(self, frame):
        now = time.monotonic()
        if self.stop.is_set() or now < self.next_frame:
            return
        self.next_frame = now + 0.25
        # Copy only the display-sized frame; JPEG encoding/disk I/O happens off-thread.
        preview = frame.copy()
        try:
            self.frames.put_nowait(preview)
        except queue.Full:
            try:
                self.frames.get_nowait()
            except queue.Empty:
                pass
            try:
                self.frames.put_nowait(preview)
            except queue.Full:
                pass

    def _warn(self):
        now = time.monotonic()
        if now - self.last_warning > 10:
            self.last_warning = now
            print("[LIVE CCTV] Gagal menerbitkan frame. Periksa folder dan izin akses.", flush=True)

    def _run(self):
        while not self.stop.is_set():
            try:
                frame = self.frames.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok and not self.stop.is_set():
                    self.temp.write_bytes(encoded.tobytes())
                    os.replace(self.temp, self.target)
            except (OSError, cv2.error):
                self._warn()
            finally:
                try:
                    self.temp.unlink(missing_ok=True)
                except OSError:
                    pass

    def close(self):
        self.stop.set()
        self.worker.join(timeout=3)
        if not self.worker.is_alive():
            try:
                self.target.unlink(missing_ok=True)
                self.temp.unlink(missing_ok=True)
            except OSError:
                self._warn()
