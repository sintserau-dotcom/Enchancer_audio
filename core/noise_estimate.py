"""Two independent estimates of how much noise a recording carries.

The existing denoiser builds its noise profile from pauses only. That is a
strong anchor - in a pause there is certainly no performance - but it throws
away the other half of the same physical fact:

* **A person cannot speak and inhale at once.** Pauses hold breath and room.
* **A person cannot sound at every pitch at once.** A voice or an instrument
  occupies a few narrow bands at any instant; *a-posteriori* noise occupies
  everything, weakly, at once. That difference is measurable in speech too,
  which is why it does not need a pause at all.

This module measures both and compares them:

* ``pause_floor`` - the noise floor taken from proven-quiet frames;
* ``speech_floor`` - the noise floor inferred from the *non-tonal* part of
  the signal while it is playing, i.e. the residue that is present in every
  bin but never stands out;
* ``agreement`` - whether the two independently agree. When they do, the
  measurement is trustworthy and the denoiser can act with confidence. When
  they do not, something is off: the "pauses" are not pauses, or the
  "noise" is really a reverberant tail of the performance, or the material is
  a dense mix where nothing can be separated.

Agreement is the useful part. A single estimate can be wrong in a way that
looks sane; two independent estimates failing in the same way is unlikely, so
their disagreement is a signal in itself.

Nothing here modifies audio. It reports numbers; the caller decides.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

__all__ = [
    "NoiseEstimate",
    "estimate_noise_two_ways",
    "ESTIMATE_AGREE",
    "ESTIMATE_DISAGREE",
    "ESTIMATE_INSUFFICIENT",
]

ESTIMATE_AGREE = 0
ESTIMATE_DISAGREE = 1
ESTIMATE_INSUFFICIENT = 2

_FRAME = 2048
_HOP = 512
# Two estimates within this many dB of each other are considered consistent.
# A real noise floor measured two different ways rarely lands closer than that
# on music, and demanding more would reject usable recordings.
_AGREE_TOLERANCE_DB = 4.0
# Below this there is no noise worth reporting; below it the "floor" is the
# analyser's own resolution rather than the room.
_SILENT_FLOOR_DB = -100.0
# Pauses must sit this far below the loud frames to be believable, as in the
# denoiser itself.
_PAUSE_RANGE_DB = 15.0
# A bin is "tonal" when it stands this far above the local median spectrum:
# partials of a voice are peaks, noise is a floor.
_TONAL_PEAK_DB = 6.0


@dataclass
class NoiseEstimate:
    """Two noise floors, their agreement, and a plain-language verdict."""

    pause_floor_db: float
    speech_floor_db: float
    difference_db: float
    agreement: int
    confidence: float
    reason: str = ""
    statistics: dict = field(default_factory=dict)

    @property
    def usable(self) -> bool:
        """True when both estimates exist and agree closely enough to act on."""
        return self.agreement == ESTIMATE_AGREE and self.confidence >= 0.5

    def describe(self) -> str:
        if self.agreement == ESTIMATE_INSUFFICIENT:
            return f"Шум: недостаточно данных ({self.reason})"
        state = {ESTIMATE_AGREE: "оценки согласны",
                 ESTIMATE_DISAGREE: "оценки расходятся"}[self.agreement]
        return (
            f"Шум: паузы {self.pause_floor_db:.1f} дБ, речь "
            f"{self.speech_floor_db:.1f} дБ, {state} "
            f"(Δ {self.difference_db:+.1f} дБ)"
        )


def _levels_db(signal, n_fft, hop, block=512):
    """Frame levels in dB, frames-first, in bounded memory."""
    if signal.size < n_fft:
        signal = np.pad(signal, (0, n_fft - signal.size))
    count = 1 + (signal.size - n_fft) // hop
    window = np.hanning(n_fft).astype(np.float32)
    view = np.lib.stride_tricks.sliding_window_view(signal, n_fft)[::hop]
    out = np.empty((count, n_fft // 2 + 1), dtype=np.float32)
    for first in range(0, count, block):
        last = min(first + block, count)
        spectrum = np.fft.rfft(view[first:last] * window, axis=1)
        out[first:last] = 20.0 * np.log10(np.abs(spectrum) + 1e-12)
    return out


def _floor_from_frames(level_db, frames):
    """Per-bin low percentile over selected frames, averaged over bins."""
    if frames.size == 0:
        return float("nan")
    selected = level_db[frames]
    if selected.size == 0:
        return float("nan")
    per_bin = np.percentile(selected, 20.0, axis=0)
    # Mean of power, not of dB: a single dead bin must not define the floor.
    power = np.mean(10.0 ** (per_bin / 10.0))
    return float(10.0 * np.log10(power + 1e-20))


def _tonal_mask(level_db):
    """Bins that stand out above the local spectrum, frame by frame.

    A voice is a handful of strong partials over a weak floor. Noise is a floor
    with no partials. Removing the peaks leaves the noise, which is exactly the
    second estimate.
    """
    # Median over a wide neighbourhood approximates the broadband floor under
    # the partials without following them.
    kernel = np.ones(31, dtype=np.float32) / 31.0
    smoothed = np.apply_along_axis(
        lambda row: np.convolve(row, kernel, mode="same"), axis=1, arr=level_db)
    return level_db - smoothed > _TONAL_PEAK_DB


def _speech_floor(level_db, active_frames, tonal):
    """Noise floor inferred from the non-tonal residue while material plays."""
    if active_frames.size == 0:
        return float("nan")
    selected = level_db[active_frames]
    mask = tonal[active_frames]
    if selected.size == 0:
        return float("nan")
    residue = selected[~mask]
    if residue.size < selected.size * 0.2:
        # Almost everything is tonal: there is no floor to measure, only notes.
        return float("nan")
    # The residue is a mixture of noise and the skirts of partials. A low
    # percentile keeps the skirts out.
    return float(np.percentile(residue, 25.0))


def estimate_noise_two_ways(audio, sample_rate,
                            max_seconds: Optional[float] = 60.0) -> NoiseEstimate:
    """Measure the noise floor from pauses *and* from the playing material.

    ``audio`` is channels-first float32. The result is diagnostic: it says how
    much noise there is and whether two independent views agree, and never
    changes the audio.
    """
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    data = np.asarray(audio, dtype=np.float32)
    if data.ndim == 1:
        data = data[np.newaxis, :]
    if data.ndim != 2:
        raise ValueError("audio must be 1-D or channels-first 2-D")
    if data.shape[1] < _FRAME * 4:
        raise ValueError("audio is too short to estimate noise")
    if not np.all(np.isfinite(data)):
        raise ValueError("audio contains NaN or infinite samples")

    used = data
    if max_seconds is not None and max_seconds > 0:
        limit = int(sample_rate * max_seconds)
        if data.shape[1] > limit:
            used = data[:, :limit]
    mono = np.mean(used, axis=0, dtype=np.float32)

    level_db = _levels_db(mono, _FRAME, _HOP)
    count = level_db.shape[0]

    # Frame loudness drives the pause/active split, exactly as the denoiser does.
    broadband = 10.0 * np.log10(np.mean(10.0 ** (level_db / 10.0), axis=1) + 1e-20)
    floor_percentile = float(np.percentile(broadband, 20.0))
    loud_percentile = float(np.percentile(broadband, 92.0))
    dynamic_range = loud_percentile - floor_percentile

    statistics = {
        "frames": int(count),
        "dynamic_range_db": dynamic_range,
        "duration": float(used.shape[1] / sample_rate),
    }

    # Pauses: only believable when the material actually has depth.
    if dynamic_range < _PAUSE_RANGE_DB:
        pause_frames = np.empty(0, dtype=np.int64)
    elif floor_percentile <= _SILENT_FLOOR_DB:
        pause_frames = np.empty(0, dtype=np.int64)
    else:
        pause_frames = np.flatnonzero(broadband <= floor_percentile + 3.0)
    pause_floor = _floor_from_frames(level_db, pause_frames)

    # Active frames: everything that is not a pause. Without pauses, the loudest
    # part of the material serves as "playing".
    if pause_frames.size:
        mask = np.ones(count, dtype=bool)
        mask[pause_frames] = False
        active_frames = np.flatnonzero(mask)
    else:
        active_frames = np.flatnonzero(broadband >= loud_percentile - 6.0)

    tonal = _tonal_mask(level_db)
    speech_floor = _speech_floor(level_db, active_frames, tonal)

    statistics.update({
        "pause_frames": int(pause_frames.size),
        "active_frames": int(active_frames.size),
        "tonal_share": float(np.mean(tonal)),
    })

    if not np.isfinite(pause_floor) or not np.isfinite(speech_floor):
        reason = ("в записи нет пауз для первой оценки"
                  if not np.isfinite(pause_floor)
                  else "в материале нет нетональной части для второй оценки")
        return NoiseEstimate(
            pause_floor_db=float(pause_floor),
            speech_floor_db=float(speech_floor),
            difference_db=float("nan"),
            agreement=ESTIMATE_INSUFFICIENT,
            confidence=0.0,
            reason=reason,
            statistics=statistics,
        )

    difference = speech_floor - pause_floor
    statistics["difference_db"] = difference
    if abs(difference) <= _AGREE_TOLERANCE_DB:
        # Confidence grows as the two agree; 4 dB apart is 0.5 confidence,
        # identical estimates are 1.0.
        confidence = 1.0 - abs(difference) / (_AGREE_TOLERANCE_DB * 2.0)
        return NoiseEstimate(
            pause_floor_db=pause_floor,
            speech_floor_db=speech_floor,
            difference_db=difference,
            agreement=ESTIMATE_AGREE,
            confidence=float(np.clip(confidence, 0.0, 1.0)),
            statistics=statistics,
        )

    # Disagreement is informative: the speech estimate sits above the pause one
    # when the "noise" is the reverberant or instrumental residue of the
    # performance, and below it when the pauses were not pauses at all.
    direction = ("выше пауз — похоже, вторая оценка поймала не шум, а остаток "
                 "материала" if difference > 0 else
                 "ниже пауз — похоже, «паузы» здесь не тишина")
    return NoiseEstimate(
        pause_floor_db=pause_floor,
        speech_floor_db=speech_floor,
        difference_db=difference,
        agreement=ESTIMATE_DISAGREE,
        confidence=float(np.clip(
            1.0 - abs(difference) / (_AGREE_TOLERANCE_DB * 2.0), 0.0, 0.49)),
        reason=direction,
        statistics=statistics,
    )
