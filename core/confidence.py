"""Where is it provably noise, and where must nothing be touched?

Every denoiser has to decide, per time-frequency cell, whether what it sees is
noise or music. Each existing method makes that decision with one model, so
when it is wrong it is silently wrong: the result sounds "clean" and a quiet
cello line has been switched off.

This module does the opposite: it asks several *independent* questions about
the same cell and reports where they agree.

* **Pauses.** The recording's own silence. A cell in a stretch that the signal
  itself proves to be quiet (well below the loud frames, and not digital
  silence) is noise: something is there, and it is not the performance.
* **Tonal behaviour.** A pitched instrument or voice holds a frequency for
  tens of milliseconds, so it is present in several neighbouring frames. Hiss
  changes from frame to frame. A cell that flickers while sitting near the
  noise floor behaves like noise even in the middle of a phrase.
* **Continuity.** Noise does not stop when someone speaks. A cell whose level
  is the same during pauses as during speech is noise; a cell that appears
  only in speech belongs to the performance.

Agreement between the three is what makes a claim safe. The output is not an
audio change but a map plus a verdict, so a user can see *why* a decision was
made, and so the denoiser can be told to act only where the evidence is
unanimous.

Nothing here uses a neural network: it is the same frame-based arithmetic the
rest of ``core`` already relies on, which keeps every number explainable.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

__all__ = [
    "ConfidenceMap",
    "analyse_confidence",
    "CELL_NOISE",
    "CELL_SIGNAL",
    "CELL_UNCERTAIN",
    "CELL_SILENT",
]

# Per-cell classes. They are small integers so the map can be plotted directly.
CELL_SILENT = 0     # digitally silent: nothing to remove, nothing to protect
CELL_NOISE = 1      # all evidence says noise
CELL_SIGNAL = 2     # all evidence says performance; must not be touched
CELL_UNCERTAIN = 3  # the methods disagree; the honest answer is "unknown"

_FRAME = 2048
_HOP = 512
# A pause has to sit this far below the loud frames, the same threshold the
# noise profiler uses; below it, quiet passages are still music.
_PAUSE_RANGE_DB = 15.0
# Cells quieter than this carry nothing worth protecting and are reported as
# silent rather than as noise, so a user does not read "100 % noise" on a file
# that simply has digital gaps.
_SILENT_DB = -100.0
# A tonal event is "held" when the neighbouring frames at the same bin are
# within this band of the current one. Hiss moves more than that frame to frame.
_TONAL_TOLERANCE_DB = 6.0
# How far above the pause level a cell must sit to count as performance by the
# continuity test.
_EMERGENCE_DB = 6.0
# Ratio between the median pause level and the per-frame minimum below which a
# cell is considered steady across pause and speech.
_STEADY_DB = 3.0


@dataclass
class ConfidenceMap:
    """Evidence about every time-frequency cell, plus a plain-language verdict.

    ``classes`` holds ``CELL_*`` values with shape
    ``(freq_bins, time_frames)``. ``noise_score`` is 0..1 per cell and is what
    the classes are derived from; it is kept because a future denoiser may want
    the soft value rather than the four-way label.
    """

    classes: np.ndarray
    noise_score: np.ndarray
    times: np.ndarray
    frequencies: np.ndarray
    sample_rate: int
    verdict: str = ""
    stats: dict = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return float(self.times[-1]) if self.times.size else 0.0

    def fractions(self) -> dict:
        """Share of cells in each class, ignoring ones with no evidence."""
        total = int(self.classes.size)
        if total == 0:
            return {"noise": 0.0, "signal": 0.0, "uncertain": 0.0, "silent": 0.0}
        counts = {name: int(np.count_nonzero(self.classes == value)) for name, value in
                  (("noise", CELL_NOISE), ("signal", CELL_SIGNAL),
                   ("uncertain", CELL_UNCERTAIN), ("silent", CELL_SILENT))}
        return {name: count / total for name, count in counts.items()}

    def noise_share_over_time(self) -> np.ndarray:
        """Fraction of non-silent cells per frame that are provably noise."""
        if self.classes.size == 0:
            return np.zeros(0)
        noise = np.count_nonzero(self.classes == CELL_NOISE, axis=0)
        silent = np.count_nonzero(self.classes == CELL_SILENT, axis=0)
        informative = self.classes.shape[0] - silent
        with np.errstate(divide="ignore", invalid="ignore"):
            share = np.where(informative > 0, noise / np.maximum(informative, 1), np.nan)
        return share


def _level_frames(mono, n_fft, hop, block=1024):
    """Short-time levels in dB of ``mono`` in bounded memory.

    Returns a ``(frames, bins)`` float32 array. Only the levels are kept: the
    complex spectra are needed to compute them and nothing else, so holding
    them would double the cost for no reason. Even the levels of a long file
    are large (five minutes at 48 kHz is 28 000 frames x 1025 bins), which is
    why the GUI asks for the first 90 seconds only.
    """
    if mono.size < n_fft:
        mono = np.pad(mono, (0, n_fft - mono.size))
    count = 1 + (mono.size - n_fft) // hop
    window = np.hanning(n_fft).astype(np.float32)
    view = np.lib.stride_tricks.sliding_window_view(mono, n_fft)[::hop]
    out = np.empty((count, n_fft // 2 + 1), dtype=np.float32)
    for first in range(0, count, block):
        last = min(first + block, count)
        spectrum = np.fft.rfft(view[first:last] * window, axis=1)
        out[first:last] = 20.0 * np.log10(np.abs(spectrum) + 1e-12)
    return out


def _pause_frames(level_db) -> tuple:
    """Frame indices the signal itself proves to be quiet, and whether any exist."""
    if level_db.size == 0:
        return np.empty(0, dtype=np.int64), False
    floor = float(np.percentile(level_db, 20.0))
    loud = float(np.percentile(level_db, 92.0))
    if floor <= _SILENT_DB:
        # Digital silence: there is nothing there to profile or to remove.
        return np.empty(0, dtype=np.int64), False
    if loud - floor < _PAUSE_RANGE_DB:
        # A dense mix has relative dips, but they carry music.
        return np.empty(0, dtype=np.int64), False
    return np.flatnonzero(level_db <= floor + 3.0), True


def _tonal_hold(level_db):
    """1 where a bin holds its value across neighbouring frames, 0 where it flickers.

    A voice or instrument sustains a partial over tens of milliseconds, so the
    same bin in the previous and next frame sits close to the current level.
    Hiss is broadband and unstable: comparing it frame to frame is what
    separates "this is a note" from "this is the room".
    """
    held = np.zeros_like(level_db, dtype=bool)
    if level_db.shape[0] < 3:
        return held
    before = np.abs(level_db[1:-1] - level_db[:-2]) <= _TONAL_TOLERANCE_DB
    after = np.abs(level_db[1:-1] - level_db[2:]) <= _TONAL_TOLERANCE_DB
    held[1:-1] = before & after
    # The first and last frame have only one neighbour; treat them like an
    # interior frame rather than discarding the edges of the file.
    held[0] = np.abs(level_db[0] - level_db[1]) <= _TONAL_TOLERANCE_DB
    held[-1] = np.abs(level_db[-1] - level_db[-2]) <= _TONAL_TOLERANCE_DB
    return held


def _steady_across_levels(level_db, pause_index, has_pause):
    """1 where a bin's level barely changes between pauses and the rest.

    Room tone does not care whether someone is speaking; a note does. Comparing
    the low percentile *within the pauses* with the low percentile *outside*
    them separates stationary noise from material that only appears in the
    performance.
    """
    if level_db.size == 0 or not has_pause or pause_index.size == 0:
        return np.zeros_like(level_db, dtype=bool)
    in_pause = np.zeros(level_db.shape[0], dtype=bool)
    in_pause[pause_index] = True
    pause_db = level_db[in_pause]
    live_db = level_db[~in_pause]
    if pause_db.shape[0] == 0 or live_db.shape[0] == 0:
        return np.zeros_like(level_db, dtype=bool)
    # A low percentile in each part: noise floor rather than the loudest events.
    pause_floor = np.percentile(pause_db, 20.0, axis=0)
    live_floor = np.percentile(live_db, 20.0, axis=0)
    steady = np.abs(live_floor - pause_floor) <= _STEADY_DB
    return np.broadcast_to(steady, level_db.shape).copy()


def _score_from_evidence(pause_cell, tonal_held, steady, has_pause):
    """Combine independent observations into a 0..1 noise score.

    Averaging the three votes was the first attempt and it was wrong: inside a
    proven pause all three answers are known, yet hiss that happened to look
    steady scored 0.67 and landed in "uncertain", which is the opposite of what
    the evidence says. Agreement is a majority question, not an average.

    The rules, in order of strength:

    * inside a pause, noise-like *or* steady is enough: the signal itself proved
      that nothing is being performed there, so whatever sits at a bin is room
      tone. Two independent tests agreeing (flickering, or unchanged from the
      speech) makes it 0.9; a single one still gives 0.8.
    * outside a pause, a cell must look like noise by *both* tests - flickering
      and steady across pauses - to reach 0.85; one of them alone only reaches
      0.5, which stays "uncertain".
    * a held tonal partial outside pauses is capped at 0.2: a sustained note is
      the one thing a gate must never remove, and no other observation
      overrides that.

    The score is built in place instead of by stacking ``np.where`` results:
    each of those allocates a full copy, and on a five-minute file every copy
    is tens of megabytes.
    """
    flickery = ~tonal_held
    score = np.zeros(pause_cell.shape, dtype=np.float32)

    if has_pause:
        both = flickery & steady
        either = flickery | steady
        score[pause_cell & both] = 0.90
        score[pause_cell & either & ~both] = 0.80
        # Inside a pause but tonal and steady: a sustained room tone (a fan, a
        # fridge). Noise, but the gate should be careful.
        score[pause_cell & ~either] = 0.60
        outside = ~pause_cell
    else:
        outside = np.ones_like(pause_cell, dtype=bool)

    score[outside & flickery & steady] = 0.85
    score[outside & (flickery ^ steady)] = 0.50
    score[outside & ~flickery & ~steady] = 0.15
    # Protection comes last so nothing above can override it.
    score[tonal_held & outside] = np.minimum(score[tonal_held & outside], 0.20)
    return np.clip(score, 0.0, 1.0)


def _classify(score, level_db):
    classes = np.full(score.shape, CELL_UNCERTAIN, dtype=np.uint8)
    classes[score >= 0.75] = CELL_NOISE
    classes[score <= 0.25] = CELL_SIGNAL
    classes[level_db <= _SILENT_DB] = CELL_SILENT
    return classes


def _verdict(fractions, has_pause, has_silence):
    """One sentence a person can act on, without pretending to a certainty."""
    if not has_pause:
        if has_silence:
            return (
                "Тихие участки — цифровая тишина: в них нет шума, который стоило "
                "бы убирать. Между ними звучит материал, который трогать нельзя."
            )
        return (
            "Пауз в записи не найдено: доказать, что участок — шум, нечем. "
            "Шумоподавление здесь следует оставить выключенным."
        )
    if fractions["noise"] >= 0.5:
        return (
            "Больше половины времени-частоты — доказанный шум. Запись можно "
            "обрабатывать уверенно."
        )
    if fractions["uncertain"] >= 0.5:
        return (
            "Методы расходятся на большей части кадра: скорее всего, это "
            "плотный материал. Ослабление лучше снизить, чем повышать."
        )
    return (
        "Шум доказан лишь местами — в основном это паузы. Обрабатывать стоит "
        "только их; остальное трогать нельзя."
    )


def analyse_confidence(audio, sample_rate, max_seconds: Optional[float] = None):
    """Build a confidence map for ``audio`` (channels-first, float32).

    ``max_seconds`` limits how much of a long file is examined: the map is a
    diagnostic, and 60 seconds is enough to see whether pauses exist and where
    the material is dense. The limit is reported in ``stats`` so nothing is
    implied about the rest of the file.
    """
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    data = np.asarray(audio, dtype=np.float32)
    if data.ndim == 1:
        data = data[np.newaxis, :]
    if data.ndim != 2:
        raise ValueError("audio must be 1-D or channels-first 2-D")
    if data.shape[1] < 2:
        raise ValueError("audio must contain at least two samples")
    if not np.all(np.isfinite(data)):
        raise ValueError("audio contains NaN or infinite samples")

    analysed = data
    truncated = False
    if max_seconds is not None and max_seconds > 0:
        limit = int(sample_rate * float(max_seconds))
        if data.shape[1] > limit:
            analysed = data[:, :limit]
            truncated = True

    mono = np.mean(analysed, axis=0, dtype=np.float32)
    n_fft = _FRAME
    hop = _HOP
    level_db = _level_frames(mono, n_fft, hop)

    # Everything above works frames-first because that is how the FFT returns
    # it; the public map is (frequencies, times) so it can be plotted directly.
    frames = level_db.shape[0]
    frame_rms_db = 20.0 * np.log10(
        np.sqrt(np.mean(
            np.lib.stride_tricks.sliding_window_view(mono, n_fft)[::hop][:frames] ** 2,
            axis=1)) + 1e-12)

    pause_index, has_pause = _pause_frames(frame_rms_db)
    # level_db is (frames, bins), so pause cells are indexed by frame first.
    pause_cell = np.zeros(level_db.shape, dtype=bool)
    if has_pause and pause_index.size:
        pause_cell[pause_index, :] = True

    tonal_held = _tonal_hold(level_db)
    steady = _steady_across_levels(level_db, pause_index, has_pause)
    score = _score_from_evidence(pause_cell, tonal_held, steady, has_pause)
    classes = _classify(score, level_db)

    # classes is still frames-first here; times belong to the second axis
    # *after* the transpose below, which is why they are built from frames.
    times = np.arange(frames, dtype=np.float64) * hop / sample_rate
    frequencies = np.fft.rfftfreq(n_fft, 1.0 / float(sample_rate))

    result = ConfidenceMap(
        classes=np.ascontiguousarray(classes.T),
        noise_score=np.ascontiguousarray(score.T),
        times=times,
        frequencies=frequencies,
        sample_rate=sample_rate,
    )
    fractions = result.fractions()
    result.verdict = _verdict(fractions, has_pause, fractions["silent"] >= 0.05)
    result.stats = {
        "has_pause": has_pause,
        "pause_frames": int(pause_index.size) if has_pause else 0,
        "frames": int(classes.shape[1]),
        "bins": int(classes.shape[0]),
        "duration": float(analysed.shape[1] / sample_rate),
        "truncated": truncated,
        **{f"fraction_{name}": value for name, value in fractions.items()},
    }
    return result
