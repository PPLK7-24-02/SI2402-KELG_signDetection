"""Async API bridge for SAFE SPACE V4; no HTTP or SQLite I/O on the AI thread."""
from __future__ import annotations

import json
import logging
import os
import queue
import re
import random
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from dotenv import dotenv_values

LOG = logging.getLogger("safe_space.api")


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def build_payload(evt, samples, camera_id, session_id):
    # The same tracker/hand samples used by cctv_v4.update_state.
    samples = list(samples)
    if not samples:
        raise ValueError("Temporal evidence missing")
    return {
        "eventId": str(uuid.uuid4()), "sessionId": session_id,
        "cctvId": camera_id, "jenisIsyarat": "SIBI_B",
        "eventType": evt["event_type"], "confidenceScore": float(evt["score"]),
        "detectedAt": utc_now(), "timeSeconds": float(evt["time_seconds"]),
        "personId": int(evt["person_id"]), "hand": evt["hand"],
        "sourceType": "live", "verified": False, "method": evt["method"],
        "evidence": {"samples": len(samples),
                     "positiveSamples": sum(bool(b) for _, b in samples),
                     "spanSeconds": round(float(samples[-1][0]-samples[0][0]), 6)},
        "snapshotUrl": None,
    }


class ApiClient:
    def __init__(self, url, key, camera_id, db_path, transport=None):
        u = urlsplit(url)
        if not (u.scheme == "https" or (u.scheme == "http" and u.hostname in ("localhost", "127.0.0.1", "::1"))):
            raise ValueError("API wajib HTTPS, kecuali pengujian localhost")
        if not u.hostname or u.username or u.password or u.query or u.fragment or not url.endswith("/api/ai/detections"):
            raise ValueError("URL API tidak valid")
        if len(key) < 32 or key.startswith("REPLACE_") or not re.fullmatch(r"[A-Za-z0-9_-]{1,30}", camera_id):
            raise ValueError("API key / CCTV ID belum dikonfigurasi")
        self.url, self.key, self.camera_id = url, key, camera_id
        self.session_id = str(uuid.uuid4())
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.transport = transport
        self.queue = queue.Queue(maxsize=512)
        self.stop = threading.Event()
        self.worker = threading.Thread(target=self._run, name="safe-space-api", daemon=True)
        conn = self._connect()
        try:
            conn.execute("""CREATE TABLE IF NOT EXISTS outbox (
                event_id TEXT PRIMARY KEY, camera_id TEXT NOT NULL, payload TEXT NOT NULL,
                created REAL NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
                next_attempt REAL NOT NULL DEFAULT 0, state TEXT NOT NULL DEFAULT 'pending',
                last_error TEXT)""")
            conn.commit()
        finally:
            conn.close()

    @classmethod
    def from_env(cls, source_kind):
        cfg = {**dotenv_values(Path(__file__).resolve().parent / ".env"), **os.environ}
        if source_kind != "camera" or str(cfg.get("AI_API_ENABLED", "")).lower() != "true":
            return None
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        return cls(cfg.get("AI_API_URL", ""), cfg.get("AI_API_KEY", ""),
                   cfg.get("AI_CCTV_ID", ""), cfg.get("AI_OUTBOX_PATH") or
                   str(Path(__file__).resolve().parent / "outputs" / "api_outbox.sqlite3"))

    def _connect(self):
        return sqlite3.connect(self.path, timeout=3)

    def start(self):
        self.worker.start()

    def enqueue(self, evt, samples):
        """Called only on new V4 event; no network/disk here. False leaves local JSON as fallback."""
        try:
            payload = build_payload(evt, samples, self.camera_id, self.session_id)
            evt["api_payload"] = payload  # local fallback contains the SAME idempotency key
            if self.stop.is_set() or not self.worker.is_alive():
                LOG.error("Worker API tidak aktif; event tersimpan di output lokal")
                return False
            self.queue.put_nowait(payload)
            return True
        except (queue.Full, ValueError, TypeError, KeyError):
            LOG.error("Event API tidak masuk antrean; periksa output lokal dan kesehatan worker")
            return False

    def close(self, timeout=10):
        self.stop.set()
        if self.worker.is_alive():
            self.worker.join(timeout)
        if self.worker.is_alive():
            LOG.warning("Worker masih aktif saat shutdown; cek outbox dan output lokal")

    def _persist(self, conn, block=0):
        try:
            payload = self.queue.get(timeout=block) if block else self.queue.get_nowait()
        except queue.Empty:
            return False
        try:
            conn.execute("INSERT OR IGNORE INTO outbox(event_id,camera_id,payload,created) VALUES(?,?,?,?)",
                         (payload["eventId"], self.camera_id, json.dumps(payload, allow_nan=False), time.time()))
            conn.commit()
        except Exception:
            LOG.error("Gagal menyimpan event %s ke outbox; coba ulang dari output lokal", payload["eventId"])
            conn.rollback()
            try:
                self.queue.put_nowait(payload)
            except queue.Full:
                LOG.error("Antrean penuh; event %s perlu pemulihan manual", payload["eventId"])
            time.sleep(0.25)
        finally:
            self.queue.task_done()
        return True

    def _deliver(self, conn, http):
        row = conn.execute("""SELECT event_id,payload,created,attempts FROM outbox
            WHERE camera_id=? AND state='pending' AND next_attempt<=?
            ORDER BY next_attempt,created LIMIT 1""", (self.camera_id, time.time())).fetchone()
        if not row:
            return False
        event_id, raw, created, attempts = row
        if time.time()-created >= 86400:
            conn.execute("UPDATE outbox SET state='dead',last_error='expired' WHERE event_id=?", (event_id,))
            conn.commit()
            LOG.error("Event %s expired; review manual diperlukan", event_id)
            return True
        retry_after = 0.0
        try:
            response = http.post(self.url, content=raw, headers={"Authorization": "Bearer " + self.key, "Content-Type": "application/json"})
            if response.status_code in (200, 201):
                body = response.json()
                if isinstance(body, dict) and body.get("ok") is True and body.get("eventId") == event_id:
                    conn.execute("DELETE FROM outbox WHERE event_id=?", (event_id,))
                    conn.commit()
                    LOG.info("Event %s: %s", event_id, body.get("disposition"))
                    return True
                reason = "invalid_ack"
            elif response.status_code in (408, 429) or response.status_code >= 500:
                reason = f"http_{response.status_code}"
                try:
                    retry_after = max(0.0, min(300.0, float(response.headers.get("Retry-After", "0"))))
                except ValueError:
                    pass
            else:
                reason = f"http_{response.status_code}"
                conn.execute("UPDATE outbox SET state='dead',last_error=? WHERE event_id=?", (reason,event_id))
                conn.commit()
                LOG.error("Event %s ditolak (%s); periksa konfigurasi/dead-letter",event_id,reason)
                return True
        except (httpx.RequestError, ValueError):
            reason = "network_or_invalid_response"
        # Backoff uses the SAME event ID and payload. Retry survives process restart.
        delay = max(retry_after, min(300, 2 ** min(attempts, 8)) + random.random())
        conn.execute("UPDATE outbox SET attempts=attempts+1,next_attempt=?,last_error=? WHERE event_id=?",
                     (time.time()+delay,reason,event_id))
        conn.commit()
        LOG.warning("Event %s menunggu retry (%s)",event_id,reason)
        return True

    def _run(self):
        conn = self._connect()
        try:
            with httpx.Client(timeout=httpx.Timeout(5.0, connect=3.0),
                              follow_redirects=False, trust_env=False, transport=self.transport) as http:
                while not self.stop.is_set():
                    # Drain available events, then try one due delivery; never block detector.
                    for _ in range(64):
                        if not self._persist(conn):
                            break
                    if not self._deliver(conn,http):
                        self._persist(conn,block=0.25)
                # Flush memory to local disk; unsent events are retried on next run.
                for _ in range(self.queue.qsize()):
                    self._persist(conn)
        except Exception:
            LOG.exception("Worker API berhenti; cek SQLite / output lokal")
        finally:
            conn.close()
