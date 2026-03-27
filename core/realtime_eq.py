import os
import tempfile
import threading

import numpy as np
from pedalboard import (
    Compressor,
    Gain,
    HighShelfFilter,
    Limiter,
    LowShelfFilter,
    PeakFilter,
    Pedalboard,
    Reverb,
)
from shared.audio_io import load_audio, write_audio

class RealtimeEQ:
    """Загружает аудио в RAM, применяет pedalboard при каждом изменении."""

    def __init__(self):
        self._raw = None
        self._sr = 44100
        self._temp_path = None
        self._lock = threading.Lock()

    @property
    def loaded(self):
        return self._raw is not None

    @property
    def duration(self):
        return self._raw.shape[1] / self._sr if self._raw is not None else 0.0

    def load(self, path):
        audio, sr = load_audio(path, sr=44100, mono=False)
        if audio.ndim == 1:
            audio = np.stack([audio, audio])
        self._raw = audio.astype(np.float32)
        self._sr = sr

    def render(self, settings):
        """Применяет эффекты и сохраняет temp WAV."""
        if self._raw is None:
            return None

        with self._lock:
            audio = self._raw.copy()
            board = Pedalboard([])

            for key, freq, cls, kw in [
                ("eq_bass_gain", 120, LowShelfFilter, {}),
                ("eq_mid_gain", 1000, PeakFilter, {"q": 1.0}),
                ("eq_high_gain", 6000, HighShelfFilter, {}),
            ]:
                g = settings.get(key, 0)
                if g != 0:
                    board.append(cls(cutoff_frequency_hz=freq, gain_db=g, **kw))

            ct = settings.get("compressor_threshold", 0)
            if ct < 0:
                board.append(Compressor(
                    threshold_db=ct,
                    ratio=settings.get("compressor_ratio", 3),
                    attack_ms=10, release_ms=250))

            if settings.get("exciter_drive", 1.0) > 1.0:
                board.append(Gain(gain_db=settings["exciter_drive"] * 2))

            rw = settings.get("reverb_wet", 0)
            if rw > 0:
                board.append(Reverb(
                    room_size=settings.get("reverb_room_size", 0.3),
                    wet_level=rw, dry_level=1.0 - rw))

            lt = settings.get("limiter_threshold", -0.5)
            if lt < 0:
                board.append(Limiter(threshold_db=lt, release_ms=80))

            processed = board(audio, self._sr)
            mx = np.max(np.abs(processed))
            if mx > 1.0:
                processed = processed / mx * 0.95

            old = self._temp_path
            fd, self._temp_path = tempfile.mkstemp(suffix=".wav", prefix="rteq_")
            os.close(fd)
            write_audio(self._temp_path, processed.T.astype(np.float32),
                        self._sr, subtype="PCM_16")

            if old and os.path.exists(old):
                try:
                    os.remove(old)
                except Exception:
                    pass

            return self._temp_path

    def cleanup(self):
        if self._temp_path and os.path.exists(self._temp_path):
            try:
                os.remove(self._temp_path)
            except Exception:
                pass


# ─────────────────────────────────────────────
#  AI РАЗДЕЛЕНИЕ (Python API)
# ─────────────────────────────────────────────
