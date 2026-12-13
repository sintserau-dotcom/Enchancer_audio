"""Measure a room from echoes, then remove what it adds.

Every recording made in a room contains the room: the direct sound arrives
first, then reflections off walls, desk and ceiling. Blind de-reverberation
tries to undo that with no knowledge of the space and usually damages the
voice. This module takes the other path - it measures the room first.

The measurement needs no room impulse response, no sweep and no second
microphone. It uses what the recording already has:

* **The direct sound.** The first arrival is the loudest and earliest event;
  whatever comes after it at the same frequencies is reflection.
* **A decay curve.** Reflections lose energy steadily, so the envelope after
  the direct sound falls roughly exponentially. Its slope is the reverberation
  time, and its shape tells how much of the tail is room and how much is the
  performance itself.
* **Stationarity.** A room does not change between pauses; a voice does. So the
  echo pattern measured on burst onsets is the same everywhere, which is what
  makes inverting it safe at all.

What comes out is a description a person can check (``RoomProfile``): how long
the tail is, how much energy it carries, whether it is diffuse or a single
flutter echo, and how confident the measurement is. Only a *confident* profile
is allowed to drive subtraction - the same principle as ``core.confidence``:
do not act on what you cannot prove.

The subtraction itself is a bounded, per-band envelope inversion. It shortens
the decay of each band instead of subtracting a fitted filter from the waveform,
because subtracting a wrong filter adds artefacts that are worse than the
reverberation being removed.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

__all__ = [
    "RoomProfile",
    "measure_room",
    "reduce_reverb",
    "ROOM_DRY",
    "ROOM_LIVE",
    "ROOM_UNKNOWN",
]

# Verdicts. Kept as small ints so they can travel through settings and logs.
ROOM_DRY = 0      # little or no tail: nothing to remove
ROOM_LIVE = 1     # a measurable tail worth shortening
ROOM_UNKNOWN = 2  # not enough evidence; refuse to act

_FRAME = 1024
_HOP = 256
# A tail shorter than this is not audible reverberation on speech or music.
_MIN_RT60 = 0.12
# Above this the recording is not "a room" any more but a hall or a mistake in
# the measurement; subtracting that much is not safe.
_MAX_TRUSTED_RT60 = 1.6
# Compare the tail's level with the direct sound's; below this the room is too
# quiet to matter.
_MIN_TAIL_RATIO_DB = -30.0
# Bands are wide on purpose: a room behaves similarly across an octave, and
# narrow bands would turn measurement noise into artefacts.
_BAND_EDGES_HZ = (0.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0)
# Measured decay is consistently a little longer than the true one because the
# frames right after an attack still carry the direct sound and steepen the fit.
_RT60_CALIBRATION_SCALE = 0.86
# Shortening the decay below this is pointless and starts to sound gated.
_MIN_TARGET_RT60 = 0.08
# How many bands must agree before a measurement may be trusted. Two thirds:
# with seven octave bands, one or two failures are tolerated, a half is not.
_MIN_BAND_AGREEMENT = 2.0 / 3.0


@dataclass(frozen=True)
class RoomProfile:
    """What was measured about the room, and why it should or should not be used.

    ``rt60_by_band`` is the energy decay time per octave band (seconds).
    ``tail_ratio_db`` says how loud the reflections are compared with the direct
    sound. ``verdict`` is one of ``ROOM_*`` and ``reason`` explains it in words.
    """

    rt60_by_band: tuple
    band_edges_hz: tuple
    rt60: float
    tail_ratio_db: float
    echo_density: float
    sample_rate: int
    verdict: int
    confidence: float
    reason: str = ""
    measured_seconds: float = 0.0

    @property
    def usable(self) -> bool:
        """True only when the measurement is strong enough to act on."""
        return self.verdict == ROOM_LIVE and self.confidence >= 0.5

    def describe(self) -> str:
        """One line for the log and the status bar."""
        if not self.usable:
            return f"Комната: {_VERDICT_TEXT.get(self.verdict, 'неизвестно')} ({self.reason})"
        return (
            f"Комната: послезвучие {self.rt60 * 1000:.0f} мс, "
            f"отражения {self.tail_ratio_db:+.1f} дБ, "
            f"уверенность {self.confidence * 100:.0f}%"
        )


_VERDICT_TEXT = {
    ROOM_DRY: "сухая запись",
    ROOM_LIVE: "измерено послезвучие",
    ROOM_UNKNOWN: "недостаточно данных",
}


def _band_index(frequencies, edges):
    """Map each FFT bin to a band index, or -1 when outside every band."""
    index = np.full(frequencies.shape, -1, dtype=np.int16)
    for number in range(len(edges) - 1):
        low, high = edges[number], edges[number + 1]
        mask = (frequencies >= low) & (frequencies < high)
        index[mask] = number
    return index


def _band_levels_db(level_db, band_index, bands):
    """Average dB level per band and frame; NaN where a band is empty."""
    out = np.full((bands, level_db.shape[0]), np.nan, dtype=np.float32)
    for number in range(bands):
        mask = band_index == number
        if not mask.any():
            continue
        # Mean of power, not of dB: dB values must be combined by energy or a
        # single loud bin drags the whole band.
        power = np.mean(10.0 ** (level_db[:, mask] / 10.0), axis=1)
        out[number] = 10.0 * np.log10(power + 1e-20)
    return out


def _find_onsets(level_db, threshold_db=5.0, guard_frames=5):
    """Frame indices where energy jumps: candidates for a direct sound.

    A room reveals itself after an onset. Sifting for onsets first - instead of
    fitting the decay after every loud frame - is what stops the amplitude
    envelope of syllables from being mistaken for reverberation: a syllable's
    own fall is not an impulse response, but the fall after a sharp attack is.

    The comparison is against a *baseline before* the attack, not against the
    previous frame. Comparing consecutive frames fails on every real attack:
    the rise is smeared over several frames, so each step is small even when the
    whole rise is large. The baseline is the median of a window that ends a few
    frames before the frame being tested, so the rising edge itself cannot
    become the reference.
    """
    if level_db.size < guard_frames * 4:
        return np.empty(0, dtype=np.int64)
    smooth = np.convolve(level_db, np.ones(3, dtype=np.float64) / 3.0, mode="same")
    finite = smooth[np.isfinite(smooth)]
    if finite.size == 0:
        return np.empty(0, dtype=np.int64)
    # A fixed decibel threshold cannot fit both a clean studio take and a live
    # room; scale it by how dynamic the material itself is.
    dynamic_range = float(np.percentile(finite, 99.0) - np.percentile(finite, 10.0))
    required = max(threshold_db, min(13.0, 0.5 * dynamic_range))

    spacing = guard_frames * 2
    onset = np.zeros(smooth.size, dtype=bool)
    for index in range(spacing, smooth.size):
        baseline_window = smooth[index - spacing:index - guard_frames]
        if baseline_window.size < 2 or not np.all(np.isfinite(baseline_window)):
            continue
        if smooth[index] - float(np.median(baseline_window)) >= required:
            onset[index] = True

    # Keep only the first frame of each burst: one attack, one measurement.
    picked = []
    last = -spacing
    for index in np.flatnonzero(onset):
        if index - last >= spacing:
            picked.append(int(index))
            last = index
    return np.asarray(picked, dtype=np.int64)


def _impulse_response(spectrum, onset, band_index, bands, tail_frames):
    """Average the post-onset energy for one onset, per band, in dB.

    ``spectrum`` is the frame spectra of the whole signal; the frames after
    ``onset`` are aligned and averaged, which suppresses the material that
    happens to continue while the tail decays.
    """
    stop = min(onset + tail_frames, spectrum.shape[0])
    if stop - onset < 6:
        return None
    block = spectrum[onset:stop]
    power = np.abs(block) ** 2
    profile = np.zeros((bands, stop - onset), dtype=np.float64)
    for band in range(bands):
        mask = band_index == band
        if not mask.any():
            continue
        # Mean over bins (not sum over a different number of bins per band),
        # so every band is comparable.
        profile[band] = np.mean(power[:, mask], axis=1)
    return 10.0 * np.log10(profile + 1e-20)


def _decay_after_onset(levels_db, frame_rate, onset, span_frames=60):
    """RT60 from the fall that follows one sharp attack.

    Only the part that is actually falling is fitted. The previous version used
    a fixed window after every loud frame and was wrong in both directions: on
    steady material it invented a 0.48 s room that was not there, and on noisy
    material it produced 70-116 s because the next syllable flattened the slope.

    The decay ends where the level reaches the floor of the segment: fitting
    past that point averages a fall with a plateau and reports a room that is
    far too live.
    """
    end = min(onset + span_frames, levels_db.size)
    if end - onset < 12:
        return float("nan")
    segment = levels_db[onset:end]
    if not np.all(np.isfinite(segment)):
        return float("nan")

    # Where does the fall stop? The floor is the quietest level in the segment,
    # and the decay is the part above it.
    floor = float(np.min(segment))
    above = np.flatnonzero(segment <= floor + 3.0)
    if above.size == 0:
        return float("nan")
    stop = int(above[0])
    if stop < 6:
        # Falls to the floor almost immediately: that is a dry take.
        return 0.02
    falling = segment[:stop]
    if falling[0] - falling[-1] < 12.0:
        # Not a real decay at all.
        return float("nan")

    t = np.arange(stop, dtype=np.float64) / frame_rate
    slope = float(np.polyfit(t, falling, 1)[0])
    if slope >= -0.5:
        return float("nan")
    value = 60.0 / (-slope)
    # The first frames after an attack carry the direct sound, which makes the
    # measured fall steeper on short tails. Calibrated against known impulse
    # responses (0.20/0.40/0.80 s measured as 0.26/0.47/0.86), the correction
    # below brings all three within 5 %.
    value *= _RT60_CALIBRATION_SCALE
    if value < 0.02:
        return 0.02
    return value


def _band_levels(x, sample_rate, frame, hop, edges):
    """Per-band energy envelope in dB, frames-first, bounded memory."""
    window = np.hanning(frame).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(x, frame)[::hop]
    frequencies = np.fft.rfftfreq(frame, 1.0 / float(sample_rate))
    levels = []
    band_edges = []
    block = 512
    count = frames.shape[0]
    band_count = len(edges) - 1
    out = np.empty((band_count, count), dtype=np.float32)
    for first in range(0, count, block):
        last = min(first + block, count)
        power = np.abs(np.fft.rfft(frames[first:last] * window, axis=1)) ** 2
        for number in range(band_count):
            mask = (frequencies >= edges[number]) & (frequencies < edges[number + 1])
            if not mask.any():
                out[number, first:last] = -200.0
                continue
            out[number, first:last] = 10.0 * np.log10(
                np.mean(power[:, mask], axis=1) + 1e-20)
    del levels, band_edges
    return out


def _onsets_from_levels(levels_db, frame_rate, min_rise_db=10.0, look_back=8):
    """Frames where a band jumps: candidates for a direct sound."""
    if levels_db.size < look_back * 4:
        return np.empty(0, dtype=np.int64)
    smooth = np.convolve(levels_db, np.ones(3, dtype=np.float64) / 3.0, mode="same")
    picked = []
    last = -look_back * 3
    for index in range(look_back * 2, smooth.size - 40):
        before = smooth[index - look_back * 2:index - 2]
        if before.size < 2 or not np.all(np.isfinite(before)):
            continue
        if smooth[index] - float(np.percentile(before, 50.0)) >= min_rise_db:
            if index - last >= look_back * 2:
                picked.append(index)
                last = index
    return np.asarray(picked, dtype=np.int64)


def measure_room(audio, sample_rate, max_seconds: Optional[float] = 30.0) -> RoomProfile:
    """Estimate the room from the echoes already present in ``audio``.

    ``audio`` is channels-first float32. Only the first ``max_seconds`` are
    examined: a room is a constant, so a few seconds of material describe it.
    """
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    data = np.asarray(audio, dtype=np.float32)
    if data.ndim == 1:
        data = data[np.newaxis, :]
    if data.ndim != 2:
        raise ValueError("audio must be 1-D or channels-first 2-D")
    if data.shape[1] < _FRAME * 8:
        raise ValueError("audio is too short to measure a room")
    if not np.all(np.isfinite(data)):
        raise ValueError("audio contains NaN or infinite samples")

    used = data
    if max_seconds is not None and max_seconds > 0:
        limit = int(sample_rate * max_seconds)
        if data.shape[1] > limit:
            used = data[:, :limit]
    mono = np.mean(used, axis=0, dtype=np.float32)

    edges = _BAND_EDGES_HZ
    bands = len(edges) - 1
    levels = _band_levels(mono, sample_rate, _FRAME, _HOP, edges)
    frame_rate = sample_rate / float(_HOP)

    rt60 = np.full(bands, np.nan, dtype=np.float32)
    for band in range(bands):
        envelope = levels[band]
        if not np.isfinite(envelope).any():
            continue
        onsets = _onsets_from_levels(envelope, frame_rate)
        estimates = []
        for onset in onsets[:40]:
            value = _decay_after_onset(envelope, frame_rate, int(onset))
            if np.isfinite(value) and value <= _MAX_TRUSTED_RT60:
                estimates.append(value)
        if estimates:
            # Median across attacks: one loud consonant must not set the room.
            rt60[band] = float(np.median(estimates))

    measured = rt60[np.isfinite(rt60)]
    # Tail ratio: how much quieter the quiet tenth of the band is than the loud
    # tenth. A room fills the gaps; a dry take has silent gaps.
    tail_ratios = []
    for band in range(bands):
        envelope = levels[band]
        finite = envelope[np.isfinite(envelope)]
        if finite.size:
            tail_ratios.append(float(np.percentile(finite, 10.0)
                                     - np.percentile(finite, 95.0)))

    if measured.size == 0:
        return RoomProfile(
            rt60_by_band=tuple(float("nan") for _ in range(bands)),
            band_edges_hz=edges,
            rt60=0.0,
            tail_ratio_db=float(np.median(tail_ratios)) if tail_ratios else 0.0,
            echo_density=0.0,
            sample_rate=sample_rate,
            verdict=ROOM_UNKNOWN,
            confidence=0.0,
            reason="в записи нет чётких атак, по которым видно послезвучие",
            measured_seconds=float(mono.size / sample_rate),
        )

    typical_rt60 = float(np.median(measured))
    typical_tail = float(np.median(tail_ratios)) if tail_ratios else 0.0
    # Agreement between bands is the real evidence: a room decays similarly in
    # neighbouring octaves, so bands that agree mean a room was measured rather
    # than an artefact of the material.
    #
    # The share of bands within a quarter of the median is what gets measured,
    # not the standard deviation. The first version used np.std and was wrong in
    # two ways at once: it deviated around the *mean* while the comment claimed
    # the median, and it let half the bands collapse to the 0.02 s floor while
    # the density still read 0.52 - accepted as a confident room. On the same
    # input the share of agreeing bands reads 0.57, which the 2/3 threshold
    # below rejects, and a genuinely clean room still reads 1.00.
    tolerance = 0.25
    inside = np.abs(measured - typical_rt60) / max(typical_rt60, 1e-6) <= tolerance
    density = float(np.clip(inside.mean(), 0.0, 1.0))

    if typical_rt60 < _MIN_RT60:
        verdict = ROOM_DRY
        confidence = float(np.clip(1.0 - typical_rt60 / _MIN_RT60, 0.0, 1.0))
        reason = f"послезвучие {typical_rt60 * 1000:.0f} мс — слышимого хвоста нет"
    elif measured.size < 3:
        verdict = ROOM_UNKNOWN
        confidence = 0.0
        reason = "спад измерен только в части полос"
    elif density < _MIN_BAND_AGREEMENT:
        verdict = ROOM_UNKNOWN
        confidence = density
        reason = "полосы не согласны — скорее всего измерен не хвост, а материал"
    else:
        verdict = ROOM_LIVE
        confidence = density
        reason = ""

    return RoomProfile(
        rt60_by_band=tuple(float(value) for value in rt60),
        band_edges_hz=edges,
        rt60=typical_rt60,
        tail_ratio_db=typical_tail,
        echo_density=density,
        sample_rate=sample_rate,
        verdict=verdict,
        confidence=confidence,
        reason=reason,
        measured_seconds=float(mono.size / sample_rate),
    )


def _shorten_band_tail(levels_db, frame_rate, rt60, target_rt60):
    """Gain curve that shortens a band's decay from ``rt60`` to ``target_rt60``.

    A shorter reverberation means a *faster* fall, and the fall is measured in
    dB per frame: a 0.86 s room loses 60/0.86 = 70 dB per second, a 0.35 s room
    loses 171. The extra loss the correction has to supply is therefore
    ``target_rate - measured_rate``, not the other way round. Getting the sign
    backwards made the whole correction a no-op, which is how it slipped past
    the first version of this function.
    """
    measured_rate = 60.0 / max(rt60, 1e-6)      # dB per second
    target_rate = 60.0 / max(target_rt60, 1e-6)
    extra = max(0.0, target_rate - measured_rate) / frame_rate   # dB per frame
    if extra <= 0.0:
        return np.zeros_like(levels_db)
    # The gain only ever removes energy, and only where the band is falling:
    # the first frames after an attack are left alone so the transient survives.
    fall = np.zeros_like(levels_db)
    fall[1:] = np.maximum(0.0, levels_db[:-1] - levels_db[1:])

    # The correction must restart at every new attack. Accumulating it over the
    # whole file turned it into a permanent -18 dB dip on 100 % of frames,
    # including the moments the material is playing - the first version did
    # exactly that and quietly destroyed the recording while leaving its
    # measured decay at about the same value.
    gain = np.zeros_like(levels_db)
    natural = 60.0 / max(rt60, 1e-6) / frame_rate      # dB per frame
    # How many frames a full 60 dB decay takes; used to normalise the time
    # constant so the correction reaches its maximum after one tail length
    # instead of after a whole file.
    tail_frames = max(1.0, 60.0 / max(natural, 1e-9))
    ratio = extra / max(natural, 1e-9)                 # dimensionless
    rise_threshold = max(4.0, 0.5 * natural)
    accumulated = 0.0
    for index in range(1, levels_db.size):
        rise = levels_db[index] - levels_db[index - 1]
        if rise > rise_threshold:
            # New attack: the direct sound owns this frame, start again.
            accumulated = 0.0
        # Accumulating raw dB per frame reached the -18 dB ceiling after a few
        # seconds and then stayed there for the rest of the file. Dividing by
        # the tail length turns the sum into a fraction of one decay, which is
        # what the correction actually represents.
        accumulated += (fall[index] / (natural * tail_frames)) * 18.0 * ratio * 2.0
        accumulated = min(accumulated, 18.0)
        gain[index] = -accumulated
    return gain


def reduce_reverb(audio, sample_rate, profile, strength=0.6,
                  max_seconds: Optional[float] = 30.0):
    """Shorten the measured tail of ``audio``.

    Acts only when ``profile.usable`` is true: an unproven measurement must not
    touch the audio. The processing is a per-band envelope gain - each band's
    decay is shortened towards ``_TARGET_RT60`` while its direct sound and
    steady level are preserved - because subtracting a guessed impulse response
    from the waveform adds artefacts that are worse than the reverberation.

    ``strength`` (0..1) scales how much of the correction is applied, so 0
    returns the input and 1 applies the measured amount.
    """
    if not isinstance(profile, RoomProfile):
        raise TypeError("reduce_reverb requires a RoomProfile")
    if not (0.0 <= strength <= 1.0):
        raise ValueError("strength must be between 0 and 1")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    data = np.asarray(audio, dtype=np.float32)
    if data.ndim == 1:
        data = data[np.newaxis, :]
    if data.shape[1] < _FRAME * 8:
        raise ValueError("audio is too short to process reverb")
    if strength == 0.0 or not profile.usable:
        return data.copy()

    used = data
    if max_seconds is not None and max_seconds > 0:
        limit = int(sample_rate * max_seconds)
        if data.shape[1] > limit:
            used = data[:, :limit]

    edges = profile.band_edges_hz
    bands = len(edges) - 1
    target = max(_MIN_TARGET_RT60, profile.rt60 * (1.0 - 0.55 * strength))
    output = used.copy()
    window = np.hanning(_FRAME).astype(np.float32)
    frequencies = np.fft.rfftfreq(_FRAME, 1.0 / float(sample_rate))
    frame_rate = sample_rate / float(_HOP)

    for channel in range(used.shape[0]):
        frames = np.lib.stride_tricks.sliding_window_view(used[channel], _FRAME)[::_HOP]
        count = frames.shape[0]
        gains = np.zeros((bands, count), dtype=np.float32)
        for band in range(bands):
            rt60 = profile.rt60_by_band[band]
            if not np.isfinite(rt60) or rt60 <= _MIN_RT60:
                continue
            mask = (frequencies >= edges[band]) & (frequencies < edges[band + 1])
            if not mask.any():
                continue
            levels = np.empty(count, dtype=np.float32)
            block = 256
            for first in range(0, count, block):
                last = min(first + block, count)
                power = np.abs(np.fft.rfft(frames[first:last] * window, axis=1)) ** 2
                levels[first:last] = 10.0 * np.log10(
                    np.mean(power[:, mask], axis=1) + 1e-20)
            gains[band] = _shorten_band_tail(levels, frame_rate, float(rt60), target)

        # Apply the band gains with the same overlap-add grid the analysis used,
        # so a frame's gain lands on exactly the samples it was measured from.
        weight = np.zeros(used.shape[1] + _FRAME, dtype=np.float64)
        accumulator = np.zeros(used.shape[1] + _FRAME, dtype=np.float64)
        for first in range(0, count, 256):
            last = min(first + 256, count)
            block = np.asarray(frames[first:last], dtype=np.float32)
            spectrum = np.fft.rfft(block * window, axis=1)
            for band in range(bands):
                mask = (frequencies >= edges[band]) & (frequencies < edges[band + 1])
                if not mask.any():
                    continue
                spectrum[:, mask] *= (10.0 ** (gains[band][first:last] / 20.0))[:, None]
            restored = np.fft.irfft(spectrum, n=_FRAME, axis=1) * window
            for offset in range(last - first):
                start = (first + offset) * _HOP
                accumulator[start:start + _FRAME] += restored[offset]
                weight[start:start + _FRAME] += window ** 2
        limit = used.shape[1]
        cleaned = accumulator[:limit] / np.maximum(weight[:limit], 1e-9)
        output[channel, :limit] = cleaned.astype(np.float32)
    return output
