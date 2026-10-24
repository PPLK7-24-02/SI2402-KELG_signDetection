
import time


class CameraAntiSpam:
    def __init__(
        self,
        stable_seconds=2.0,
        cooldown_seconds=30.0,
        reset_seconds=1.0,
    ):
        self.stable_seconds = stable_seconds
        self.cooldown_seconds = cooldown_seconds
        self.reset_seconds = reset_seconds

        self.detected_since = None
        self.not_detected_since = None
        self.last_sent_at = 0.0
        self.event_active = False

    def update(self, is_detected):
        """
        Dipanggil berulang kali setiap frame kamera.
        Return True hanya ketika event baru boleh dipicu.
        """
        now = time.monotonic()

        if not is_detected:
            self.detected_since = None

            if self.event_active:
                if self.not_detected_since is None:
                    self.not_detected_since = now

                # Isyarat harus menghilang selama 1 detik
                # agar kejadian dianggap sudah berakhir.
                if now - self.not_detected_since >= self.reset_seconds:
                    self.event_active = False
            else:
                self.not_detected_since = None

            return False

        # Isyarat terdeteksi lagi.
        self.not_detected_since = None

        # Jangan kirim event baru jika kejadian sebelumnya
        # masih aktif.
        if self.event_active:
            return False

        # Mulai menghitung durasi deteksi stabil.
        if self.detected_since is None:
            self.detected_since = now

        if now - self.detected_since < self.stable_seconds:
            return False

        # Terapkan cooldown per kamera.
        if now - self.last_sent_at < self.cooldown_seconds:
            return False

        # Tandai event sebagai aktif sebelum mengirim.
        self.event_active = True
        self.last_sent_at = now

        return True
