import os
import tempfile
import threading

import numpy as np
from pedalboard import (
    Compressor,
    Gain,
    HighShelfFilter,
    LowShelfFilter,
    NoiseGate,
    PeakFilter,
    Pedalboard,
    Reverb,
)
from core.denoise import estimate_noise_profile, reduce_noise
from core.limiter import peak_limit
from shared.audio_io import load_audio, write_audio


class RealtimeEQ:
    """Load audio into memory and render EQ previews in background workers."""

    def __init__(self):
        self._raw = None
        self._sr = 44100
        self._temp_path = None
        self._lock = threading.Lock()
        self._render_lock = threading.Lock()
        self._render_generation = 0
        self._closed = False

    @property
    def loaded(self):
        with self._lock:
            return self._raw is not None and not self._closed

    @property
    def duration(self):
        with self._lock:
            return self._raw.shape[1] / self._sr if self._raw is not None else 0.0

    def load(self, path):
        audio, sr = load_audio(path, sr=44100, mono=False)
        if audio.ndim == 1:
            audio = audio[np.newaxis, :]
        elif audio.shape[0] > 2:
            raise ValueError("Live EQ preview supports mono/stereo audio only")
        if audio.shape[1] == 0:
            raise ValueError("Audio file contains no samples")

        with self._lock:
            if self._closed:
                raise RuntimeError("RealtimeEQ has been cleaned up")
            self._raw = audio.astype(np.float32)
            self._sr = sr
            self._render_generation += 1

    def render(self, settings):
        """Render the latest settings and return a temporary WAV path.

        DSP work is serialized on a dedicated lock, while the state lock is
        held only for short snapshots/updates so closing or invalidating a
        render never stalls the Tk thread for the duration of the effect chain.
        """
        with self._lock:
            if self._closed or self._raw is None:
                return None
            self._render_generation += 1
            generation = self._render_generation

        with self._render_lock:
            with self._lock:
                if (self._closed or self._raw is None
                        or generation != self._render_generation):
                    return None
                audio = self._raw.copy()
                sample_rate = self._sr

            # Noise reduction runs first and outside the pedalboard, exactly
            # like core.restorer.process(). Without it the preview sounds
            # different from the file the user exports.
            if settings.get("noise_reduction", False):
                # self._raw is channels-first (channels, samples), which is the
                # layout the denoiser expects, so no transposition is needed.
                profile = estimate_noise_profile(audio, sample_rate)
                if profile.detected:
                    audio = reduce_noise(
                        audio,
                        sample_rate,
                        profile,
                        prop_decrease=settings.get("noise_prop", 0.6),
                    )

            board = Pedalboard([])
            if settings.get("gate_enabled", False):
                board.append(NoiseGate(
                    threshold_db=settings.get("gate_threshold", -60),
                    ratio=settings.get("gate_ratio", 2),
                    attack_ms=settings.get("gate_attack", 5.0),
                    release_ms=settings.get("gate_release", 200.0),
                ))
            if settings.get("deesser", False):
                board.append(PeakFilter(
                    cutoff_frequency_hz=7000, gain_db=-4.0, q=8.0))

            for key, freq, cls, kw in [
                ("eq_bass_gain", 120, LowShelfFilter, {}),
                ("eq_mid_gain", 1000, PeakFilter, {"q": 1.0}),
                ("eq_high_gain", 6000, HighShelfFilter, {}),
            ]:
                gain = settings.get(key, 0)
                if gain != 0:
                    board.append(cls(cutoff_frequency_hz=freq, gain_db=gain, **kw))

            compressor_threshold = settings.get("compressor_threshold", 0)
            if compressor_threshold < 0:
                board.append(Compressor(
                    threshold_db=compressor_threshold,
                    ratio=settings.get("compressor_ratio", 3),
                    attack_ms=10,
                    release_ms=250,
                ))

            output_gain_db = settings.get("output_gain_db", 0.0)
            if output_gain_db != 0:
                board.append(Gain(gain_db=output_gain_db))

            reverb_wet = settings.get("reverb_wet", 0)
            if reverb_wet > 0:
                board.append(Reverb(
                    room_size=settings.get("reverb_room_size", 0.3),
                    wet_level=reverb_wet,
                    dry_level=1.0 - reverb_wet,
                ))

            processed = board(audio, sample_rate)

            # Same transparent limiter as the export: pedalboard's Limiter
            # normalises material up to its threshold, which would make the
            # preview louder than the file the user gets.
            limiter_threshold = settings.get("limiter_threshold", -0.5)
            if limiter_threshold < 0 and processed.size:
                processed = peak_limit(processed, sample_rate,
                                       limiter_threshold)

            peak = float(np.max(np.abs(processed))) if processed.size else 0.0
            if peak > 1.0:
                processed = processed / peak * 0.95

            fd, temp_path = tempfile.mkstemp(suffix=".wav", prefix="rteq_")
            os.close(fd)
            try:
                write_audio(
                    temp_path,
                    processed.T.astype(np.float32),
                    sample_rate,
                    subtype="PCM_16",
                )
            except Exception:
                try:
                    os.remove(temp_path)
                except OSError:
                    pass
                raise

            with self._lock:
                if self._closed or generation != self._render_generation:
                    stale = True
                    old_path = None
                else:
                    stale = False
                    old_path = self._temp_path
                    self._temp_path = temp_path

            if stale:
                try:
                    os.remove(temp_path)
                except OSError:
                    pass
                return None

            if old_path and old_path != temp_path:
                try:
                    os.remove(old_path)
                except OSError:
                    pass
            return temp_path

    def cleanup(self):
        """Invalidate active renders and remove the preview file without waiting on DSP."""
        with self._lock:
            self._closed = True
            self._render_generation += 1
            self._raw = None
            temp_path = self._temp_path
            self._temp_path = None

        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


# ─────────────────────────────────────────────
#  AI РАЗДЕЛЕНИЕ (Python API)
# ─────────────────────────────────────────────
