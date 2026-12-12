import logging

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

LOGGER = logging.getLogger(__name__)


class AudioRestorer:
    def __init__(self, input_path, output_path):
        self.input_path = input_path
        self.output_path = output_path
        self.audio, self.sr = load_audio(input_path, sr=None, mono=False)
        if self.audio.dtype != np.float32:
            self.audio = self.audio.astype(np.float32)
        if self.audio.ndim == 1:
            self.audio = self.audio[np.newaxis, :]
        elif self.audio.ndim == 2 and self.audio.shape[0] > 2:
            raise ValueError(
                f"Input has {self.audio.shape[0]} channels; restoration supports mono/stereo. "
                "Convert the file to stereo first instead of silently dropping channels."
            )
        self.audio = self.audio.T
        self.noise_report = None

    def reduce_noise(self, prop_decrease=0.3):
        """Denoise using a noise profile taken from quiet passages.

        Returns this instance. ``self.noise_report`` describes what happened:
        ``applied`` is ``False`` when the recording has no usable quiet region,
        in which case the audio is left untouched instead of being degraded.
        """
        profile = estimate_noise_profile(self.audio.T, self.sr)
        if not profile.detected:
            self.noise_report = {
                "applied": False,
                "reason": profile.reason,
                "dynamic_range_db": profile.dynamic_range_db,
                "coverage": profile.coverage,
            }
            return self

        self.audio = reduce_noise(
            self.audio.T, self.sr, profile, prop_decrease=prop_decrease
        ).T
        self.noise_report = {
            "applied": True,
            "reason": "",
            "dynamic_range_db": profile.dynamic_range_db,
            "coverage": profile.coverage,
            "prop_decrease": float(min(max(prop_decrease, 0.0), 1.0)),
        }
        return self

    def _limit_without_makeup(self, threshold_db, release_ms=80):
        """Peak-limit without pedalboard's makeup gain.

        ``pedalboard.Limiter`` normalises quiet material up to the threshold:
        real tracks came out +4.2 dB louder at ``threshold_db=-0.5``, and a
        -26 dBFS tone gained up to +14 dB at -6. That re-masters the audio
        instead of protecting it from clipping, so
        :func:`core.limiter.peak_limit` is used instead -- it leaves everything
        below the threshold at unity gain.
        """
        self.audio = peak_limit(self.audio, self.sr, threshold_db, release_ms)
        return self

    def apply_pedalboard(self, board):
        audio_pb = np.ascontiguousarray(self.audio.T, dtype=np.float32)
        processed = board(audio_pb, self.sr)
        self.audio = processed.T
        return self

    def save(self, subtype="PCM_16"):
        out = self.audio.copy()
        mx = np.max(np.abs(out))
        if mx > 1.0:
            out = out / mx * 0.95
        # Integer PCM exports get TPDF dither so quiet detail is not lost to
        # truncation distortion; float exports need none.
        write_audio(
            self.output_path,
            out.astype(np.float32),
            self.sr,
            subtype=subtype,
            dither=subtype.startswith("PCM_"),
        )

    def process(self, settings, output_subtype="PCM_16", progress=None):
        """Run the chain and save the result.

        ``progress`` is an optional callable taking ``(percent, message)``.
        Restoration is slow (noise profiling, then the pedalboard over the whole
        file), and an indeterminate bar leaves the user unsure whether anything
        is happening, so the stages report real numbers.
        """
        def report(percent, message):
            if progress is not None:
                try:
                    progress(int(percent), message)
                except Exception:
                    # A broken progress callback must never break the audio.
                    LOGGER.debug("Progress callback failed", exc_info=True)

        board = Pedalboard([])

        report(5, "Загрузка аудио")
        if settings.get("noise_reduction", False):
            report(15, "Поиск участков тишины")
            self.reduce_noise(prop_decrease=settings.get("noise_prop", 0.4))
            report(50, "Шумоподавление готово")

        gt = settings.get("gate_threshold", -80)
        if settings.get("gate_enabled", False):
            board.append(NoiseGate(
                threshold_db=gt,
                ratio=settings.get("gate_ratio", 2),
                attack_ms=settings.get("gate_attack", 5.0),
                release_ms=settings.get("gate_release", 200.0)))

        if settings.get("deesser", False):
            board.append(PeakFilter(cutoff_frequency_hz=7000, gain_db=-4, q=8))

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
                attack_ms=settings.get("compressor_attack", 10),
                release_ms=settings.get("compressor_release", 250)))

        output_gain_db = settings.get("output_gain_db", 0.0)
        if output_gain_db != 0:
            board.append(Gain(gain_db=output_gain_db))

        rw = settings.get("reverb_wet", 0)
        if rw > 0:
            board.append(Reverb(
                room_size=settings.get("reverb_room_size", 0.3),
                wet_level=rw, dry_level=1.0 - rw))

        report(60, "Эквалайзер, компрессор и эффекты")
        self.apply_pedalboard(board)

        # pedalboard's Limiter normalised everything up to its threshold, so
        # peak limiting runs through core.limiter instead: material below the
        # threshold keeps unity gain and only peaks are turned down.
        lt = settings.get("limiter_threshold", -0.5)
        if lt < 0:
            report(85, "Ограничение пиков")
            self._limit_without_makeup(lt)

        report(95, "Сохранение файла")
        self.save(subtype=output_subtype)
        report(100, "Готово")


# ─────────────────────────────────────────────
#  REALTIME EQ ENGINE
# ─────────────────────────────────────────────
