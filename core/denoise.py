"""Noise-floor profiling and conservative spectral-gate denoising.

Two earlier implementations were measured against each other on synthetic
speech and on real music from the ``librosa`` example corpus:

* the original ran ``noisereduce`` in non-stationary mode and deliberately
  mixed 70 % of the original high band back in, so the noise floor did not
  move and the signal-to-noise ratio dropped;
* the follow-up used ``noisereduce`` in stationary mode with an explicit
  profile. It did lower the noise floor on speech, but ``noisereduce`` decides
  per bin whether to keep it at all (a binary mask), and its threshold is a
  mean of dB values, which on music sits below the level of quiet musical
  passages. Measured on eight real music tracks with quiet passages the SNR
  got *worse* by 3.0-4.7 dB on average.

This module keeps the explicit noise profile but replaces the gate with a
soft, per-bin gain curve over dB levels:

* quiet regions (pauses, gaps between phrases) are found from short-term RMS
  and only frames that are spectrally *flat* are kept: white noise scores
  about 0.5 on spectral flatness, quiet musical phrases score 0.00-0.06, so
  the filter removes room tone candidates that are really soft music;
* the profile is only built when quiet regions are at least
  ``_MIN_DYNAMIC_RANGE_DB`` below the loud parts, because dense music also has
  relatively quiet moments that carry music, not noise;
* ``quiet < 20th percentile + slack`` is treated as "this is noise" and pushed
  down by up to ``_MAX_ATTENUATION_DB``, ramping back to 0 dB over
  ``_OVER_DB`` above the threshold, so musical detail above the noise floor is
  not switched off;
* the threshold is the 20th percentile of the profile per bin rather than its
  mean, which stays closer to the actual noise level in the presence of short
  musical events inside the quiet regions.

Measured at the default strength of 0.6: +16.1 dB SNR on synthetic speech with
pauses (noise floor in pauses -20.8 dB) and +4.3 dB SNR on real music instead
of the previous -3.0 dB, with the worst track at -0.8 dB. At the gentler
strength of 0.3 music gains +4.4 dB and no track gets worse. Processing is
skipped when no usable profile exists: pauses closer than 15 dB to the loud
parts, too little quiet material, or pauses that are digital silence.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

_FRAME = 2048
_HOP = 512
_MIN_NFFT = 512
_MAX_NFFT = 2048
_MIN_PROFILE_SAMPLES = 4096
# Quiet frames count as "pause" only when they are at least this far below the
# loud frames. Dense programme material still has *relatively* quiet moments
# (soft passages, filtered breaks) but they carry music, not noise, so a
# smaller gap must not be used to build a noise profile.
_MIN_DYNAMIC_RANGE_DB = 15.0

# Gate shape. A pure binary gate audibly "pumps" and removes quiet musical
# detail; a 6 dB ramp and a -40 dB ceiling keep the result natural while still
# removing most of the noise floor.
_OVER_DB = 6.0
_MAX_ATTENUATION_DB = 40.0
# Noise estimate per bin: 20th percentile of the profile instead of its mean so
# a few musical transients captured in the quiet region do not raise the
# threshold above the noise itself.
_PROFILE_PERCENTILE = 20.0
_PROFILE_STD_FACTOR = 2.0
# Spectral flatness (geometric / arithmetic mean of the power spectrum). Room
# tone and hiss are close to white and score ~0.5; quiet musical phrases are
# strongly tonal and score 0.00-0.06. Keeping only flat frames stops soft
# music from being used as a noise profile, which was the remaining source of
# SNR loss on real recordings.
_MIN_FLATNESS = 0.25
_FLATNESS_FRAME = 1024
# Flatness is measured in this band only. Resampling to 44.1/48 kHz leaves
# imaging around the original Nyquist: on a 24 kHz source the full-band score
# of clearly audible hiss collapsed from 0.561 to 2.5e-06, so real noise looked
# tonal and no profile was built. 300-6000 Hz stays free of that artefact and
# still separates hiss (~0.5) from music (~0.00-0.33).
_FLATNESS_BAND_HZ = (300.0, 6000.0)
# A noise floor is stationary, so a few hundred frames describe it as well as
# tens of thousands do (a 5-minute file otherwise holds 40+ MB).
_MAX_PROFILE_FRAMES = 256
# A quiet region this far down is digital silence rather than a noise floor.
_SILENT_FLOOR_DB = -100.0


@dataclass(frozen=True)
class NoiseProfile:
    """Explicit noise estimate taken from quiet regions of the recording.

    ``frames`` holds individual analysis frames (channels, frames, frame_len)
    taken from the quiet regions. Gluing those regions into one signal (the
    old representation) put hard jumps where pauses met: at 48 kHz that
    inflated the per-bin standard deviation to 26 dB, the gate threshold rose
    above the material and pauses were only attenuated by 1.7 dB instead of 15.
    """

    samples: Optional[np.ndarray]
    floor_db: float
    loud_db: float
    dynamic_range_db: float
    coverage: float
    reason: str = ""
    frames: Optional[np.ndarray] = None

    @property
    def detected(self) -> bool:
        return self.samples is not None


def _frame_levels_db(mono, frame=_FRAME, hop=_HOP):
    """Return short-term RMS in dBFS for every analysis frame."""
    if mono.size < frame:
        return np.empty(0, dtype=np.float64)
    count = 1 + (mono.size - frame) // hop
    # Strided view keeps the frames free, but squaring them materialises a
    # (frames x frame) float64 block: 10 minutes at 48 kHz is 56 000 frames and
    # ~920 MB. Summing squares block by block keeps the same values (the sum is
    # over the frame, not across frames) with bounded memory.
    view = np.lib.stride_tricks.sliding_window_view(mono, frame)[::hop]
    levels = np.empty(count, dtype=mono.dtype)
    for first in range(0, count, _GATE_BLOCK_FRAMES):
        last = min(first + _GATE_BLOCK_FRAMES, count)
        block = view[first:last]
        # Same dtype and same order as the whole-array expression, so the
        # frame levels stay bit-identical; only the memory is bounded.
        rms = np.sqrt(np.mean(block * block, axis=1) + 1e-24)
        levels[first:last] = 20.0 * np.log10(rms + 1e-12)
    return levels


def _spectral_flatness(samples, sample_rate=_FRAME * 10):
    """Spectral flatness of one frame: ~1 for white noise, ~0 for a tone.

    Measured only inside ``_FLATNESS_BAND_HZ`` so that resampling artefacts
    cannot make broadband noise look tonal.
    """
    window = np.hanning(samples.size)
    power = np.abs(np.fft.rfft(samples * window)) ** 2 + 1e-20
    freqs = np.fft.rfftfreq(samples.size, 1.0 / float(sample_rate))
    band = (freqs >= _FLATNESS_BAND_HZ[0]) & (freqs <= _FLATNESS_BAND_HZ[1])
    if band.sum() >= 8:
        power = power[band]
    return float(np.exp(np.mean(np.log(power))) / np.mean(power))


def _noise_like_frames(mono, quiet_frames, sample_rate):
    """Keep only quiet frames whose spectrum is flat, i.e. noise-like."""
    selected = []
    for index in quiet_frames:
        start = int(index) * _HOP
        block = mono[start:start + _FLATNESS_FRAME]
        if block.size < _FLATNESS_FRAME:
            break
        if _spectral_flatness(block, sample_rate) >= _MIN_FLATNESS:
            selected.append(int(index))
    return np.asarray(selected, dtype=np.int64)


def _quiet_mask(mono, sample_rate):
    """Return (frame indices, stats) describing detected quiet regions."""
    levels = _frame_levels_db(mono)
    if levels.size < 8:
        return None, {
            "floor_db": float("nan"),
            "loud_db": float("nan"),
            "dynamic_range_db": float("nan"),
            "coverage": 0.0,
            "reason": "too short for noise profiling",
        }

    floor_db = float(np.percentile(levels, 20.0))
    loud_db = float(np.percentile(levels, 92.0))
    dynamic_range_db = loud_db - floor_db

    # A recording without a meaningful difference between its quiet and loud
    # frames offers no reliable noise estimate. Processing in that situation
    # is what produced SNR loss before, so we report it instead of guessing.
    if dynamic_range_db < _MIN_DYNAMIC_RANGE_DB:
        return None, {
            "floor_db": floor_db,
            "loud_db": loud_db,
            "dynamic_range_db": dynamic_range_db,
            "coverage": 0.0,
            "reason": (
                "no pause deep enough to profile noise "
                f"(quiet-to-loud range {dynamic_range_db:.1f} dB, "
                f"needs {_MIN_DYNAMIC_RANGE_DB:.0f} dB)"
            ),
        }

    quiet_frames = np.flatnonzero(levels <= floor_db + 3.0)
    if quiet_frames.size == 0:
        return None, {
            "floor_db": floor_db,
            "loud_db": loud_db,
            "dynamic_range_db": dynamic_range_db,
            "coverage": 0.0,
            "reason": "no quiet passages to profile",
        }

    # Pauses that are digital silence carry no noise at all: there is nothing
    # to remove, and building a profile from zeros would be meaningless.
    if floor_db <= _SILENT_FLOOR_DB:
        return None, {
            "floor_db": floor_db,
            "loud_db": loud_db,
            "dynamic_range_db": dynamic_range_db,
            "coverage": 0.0,
            "reason": (
                "no noise floor to remove: quiet passages are silent "
                f"(floor {floor_db:.0f} dBFS)"
            ),
        }

    # Prefer frames whose spectrum is flat (hiss, room tone). Tonal residual in
    # the pauses -- mains hum, for instance -- is still noise, so when nothing
    # is flat the quiet frames are used as they are.
    noise_frames = _noise_like_frames(mono, quiet_frames, sample_rate)
    if noise_frames.size == 0:
        noise_frames = quiet_frames

    coverage = float(min(mono.size, noise_frames.size * _HOP
                         + _FRAME)) / float(mono.size)
    return noise_frames, {
        "floor_db": floor_db,
        "loud_db": loud_db,
        "dynamic_range_db": dynamic_range_db,
        "coverage": coverage,
        "reason": "",
    }


def estimate_noise_profile(audio, sample_rate):
    """Estimate the noise floor from quiet regions of ``audio``.

    ``audio`` is channels-first, shape ``(channels, samples)``. Returns a
    :class:`NoiseProfile`; ``profile.samples`` is ``None`` when the recording
    has no usable quiet region or is too short. The caller must treat that as
    "do not denoise" rather than falling back to an unguided algorithm.
    """
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    data = np.asarray(audio, dtype=np.float32)
    if data.ndim == 1:
        data = data[np.newaxis, :]
    if data.ndim != 2:
        raise ValueError("audio must be 1-D or channels-first 2-D")

    mono = np.mean(data, axis=0, dtype=np.float32)
    quiet_frames, stats = _quiet_mask(mono, sample_rate)
    if quiet_frames is None:
        return NoiseProfile(None, **stats)

    starts = [int(index) * _HOP for index in quiet_frames]
    starts = [start for start in starts if start + _FRAME <= data.shape[1]]
    if len(starts) * _FRAME < _MIN_PROFILE_SAMPLES:
        stats = dict(stats)
        stats["reason"] = (
            f"quiet region too short for a noise profile "
            f"({len(starts) * _FRAME / sample_rate:.2f} s)"
        )
        return NoiseProfile(None, **stats)

    if len(starts) > _MAX_PROFILE_FRAMES:
        picks = np.linspace(0, len(starts) - 1, _MAX_PROFILE_FRAMES)
        starts = [starts[int(round(pick))] for pick in picks]
    frames = np.stack(
        [data[:, start:start + _FRAME] for start in starts], axis=1
    ).astype(np.float32)
    profile = np.ascontiguousarray(frames.reshape(data.shape[0], -1))

    return NoiseProfile(
        profile,
        floor_db=stats["floor_db"],
        loud_db=stats["loud_db"],
        dynamic_range_db=stats["dynamic_range_db"],
        coverage=stats["coverage"],
        frames=frames,
    )


def _profile_n_fft(profile, sample_rate):
    """Pick an FFT size the noise profile can actually support."""
    available = int(profile.shape[-1])
    n_fft = _MAX_NFFT
    while n_fft > _MIN_NFFT and available < n_fft * 2:
        n_fft //= 2
    if available < n_fft * 2:
        raise ValueError("Noise profile is too short for spectral gating")
    return n_fft


def _mean_db_spectrum(samples, n_fft):
    """Mean magnitude spectrum of ``samples`` in dB, shape ``(n_fft // 2 + 1,)``."""
    hop = n_fft // 4
    if samples.size < n_fft:
        samples = np.pad(samples, (0, n_fft - samples.size))
    count = 1 + (samples.size - n_fft) // hop
    frames = np.lib.stride_tricks.sliding_window_view(samples, n_fft)[::hop][:count]
    window = np.hanning(n_fft)
    magnitude = np.abs(np.fft.rfft(frames * window, axis=1))
    return 20.0 * np.log10(magnitude.T + 1e-12)


def _noise_db_per_bin(profile, n_fft):
    """Per-bin noise spectrum statistics taken from individual profile frames."""
    frames = profile.frames
    if frames is None:
        # Fallback for profiles assembled elsewhere: frame the samples directly.
        return _mean_db_spectrum(profile.samples, n_fft)
    window = np.hanning(frames.shape[-1])
    mono = np.mean(frames, axis=0, dtype=np.float32)  # (frames, frame_len)
    magnitude = np.abs(np.fft.rfft(mono * window, axis=1))
    return 20.0 * np.log10(magnitude.T + 1e-12)


# Frames transformed per block.
#
# Building every frame of a long file at once is what used to make this module
# unusable on real recordings: a 5-minute stereo file became ~1.9 GB of float64
# spectra, an hour would need ~20 GB, and a 30-minute file was killed by the
# OOM killer during development. The gate is frame-local (the gain of a frame
# depends only on that frame and on the noise profile), so the work is
# identical when done in blocks; the block size only decides how much memory is
# in flight. Measured on 2 minutes of 48 kHz stereo: 256 frames peak at 9 MB of
# working memory and 1.75 s, 4096 frames at 449 MB and 2.36 s. Blocks are cheap,
# so favour memory.
_GATE_BLOCK_FRAMES = 256


def _gate_channel(profile, signal, n_fft, strength, mask=None):
    """Apply the soft spectral gate to one channel, in bounded memory.

    ``mask`` optionally holds, for every cell, how much of the gate may be
    applied there (1 = fully, 0 = leave untouched). It lets a caller restrict
    the gate to cells where several independent tests agree that the content is
    noise, instead of trusting the level test alone. ``None`` means "everywhere".

    Two arrays used to be sized to the whole recording: the stacked frames (for
    a 5-minute stereo file that meant ~420 MB of float64 spectra) and the
    overlap-add accumulators (~210 MB each, in float64). Both grow with the
    recording, so an hour-long file needed about 20 GB before the first sample
    came out.

    Frames are now transformed in blocks, and the accumulators are a sliding
    window of ``block span + n_fft`` samples. A sample is written out as soon
    as no later frame can touch it, which happens exactly when the next frame
    starts past it. The audio is unchanged: frames are still added to the
    accumulators in increasing order, and the partial sums are carried over
    between blocks instead of being recomputed.
    """
    noise_db = _noise_db_per_bin(profile, n_fft)
    threshold = (
        np.percentile(noise_db, _PROFILE_PERCENTILE, axis=1)
        + _PROFILE_STD_FACTOR * np.std(noise_db, axis=1)
    )

    hop = n_fft // 4
    length = signal.size
    if length < n_fft:
        # Fewer samples than one frame: the old code padded up to one frame and
        # processed a single frame, so do the same.
        signal = np.pad(signal, (0, n_fft - length))
    count = 1 + (signal.size - n_fft) // hop
    window = np.hanning(n_fft)
    # Kept in float64 exactly as before: casting it to float32 shifted the
    # result by one ULP, and this refactor must not change the audio at all.
    frame_window = window ** 2
    view = np.lib.stride_tricks.sliding_window_view(signal, n_fft)[::hop]

    span = min(_GATE_BLOCK_FRAMES, count) * hop
    buffer_size = span + n_fft
    output = np.zeros(buffer_size, dtype=np.float64)
    weight = np.zeros(buffer_size, dtype=np.float64)
    result = np.empty(signal.size, dtype=np.float32)
    written = 0

    for first in range(0, count, _GATE_BLOCK_FRAMES):
        last = min(first + _GATE_BLOCK_FRAMES, count)
        frames = view[first:last]
        spectrum = np.fft.rfft(frames * window, axis=1)
        level_db = 20.0 * np.log10(np.abs(spectrum) + 1e-12)
        # 0 below the threshold (pure noise), 1 at threshold + _OVER_DB (signal).
        above = np.clip((level_db - threshold) / _OVER_DB, 0.0, 1.0)
        gain_db = -_MAX_ATTENUATION_DB * strength * (1.0 - above)
        if mask is not None:
            # mask is (freq_bins, time_frames); the block here is frames-first.
            block_mask = mask[:, first:last].T
            gain_db = gain_db * block_mask
        attenuated = spectrum * 10.0 ** (gain_db / 20.0)
        blocks = np.fft.irfft(attenuated, n=n_fft, axis=1) * frame_window

        for offset in range(last - first):
            start = first * hop + offset * hop - written
            output[start:start + n_fft] += blocks[offset]
            weight[start:start + n_fft] += frame_window

        # Every frame that can still cover a sample below ``complete`` has been
        # added: later frames start at or after it.
        complete = min((last - 1) * hop, signal.size)
        if complete > written:
            take = complete - written
            result[written:complete] = (
                output[:take] / np.maximum(weight[:take], 1e-9)
            ).astype(np.float32)
            remaining = buffer_size - take
            output[:remaining] = output[take:]
            weight[:remaining] = weight[take:]
            output[remaining:] = 0.0
            weight[remaining:] = 0.0
            written = complete
            # Positions in the buffer are relative to ``written`` from now on.

    if written < signal.size:
        take = signal.size - written
        result[written:] = (
            output[:take] / np.maximum(weight[:take], 1e-9)
        ).astype(np.float32)
    return result[:length]


def reduce_noise(audio, sample_rate, profile, prop_decrease=0.6, mask=None):
    """Attenuate the profiled noise floor with a soft spectral gate.

    ``prop_decrease`` scales how far bins that look like noise are pushed down
    (0 = nothing, 1 = the full 40 dB ceiling). ``mask`` optionally restricts the
    gate per time-frequency cell (see :func:`_gate_channel`); the
    ``use_confidence`` path in the GUI builds it from ``core.confidence``.
    Returns channels-first float32 audio with the same shape as ``audio``.
    """
    if not isinstance(profile, NoiseProfile) or not profile.detected:
        raise ValueError("reduce_noise requires a detected noise profile")
    if not np.isfinite(prop_decrease) or not 0.0 <= prop_decrease <= 1.0:
        raise ValueError("prop_decrease must be between 0 and 1")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")

    data = np.asarray(audio, dtype=np.float32)
    if data.ndim == 1:
        data = data[np.newaxis, :]
    if data.ndim != 2:
        raise ValueError("audio must be 1-D or channels-first 2-D")
    samples = profile.samples
    if samples.ndim == 1:
        samples = samples[np.newaxis, :]
    if samples.shape[0] not in (1, data.shape[0]):
        raise ValueError("Noise profile channel count does not match the audio")

    n_fft = _profile_n_fft(samples, sample_rate)
    processed = np.empty_like(data)
    strength = float(prop_decrease)
    for channel in range(data.shape[0]):
        if profile.frames is not None and profile.frames.shape[0] > 1:
            frames = profile.frames[channel]
            single = NoiseProfile(
                np.ascontiguousarray(frames.reshape(-1)),
                floor_db=profile.floor_db,
                loud_db=profile.loud_db,
                dynamic_range_db=profile.dynamic_range_db,
                coverage=profile.coverage,
                frames=frames[np.newaxis, ...],
            )
        else:
            reference = samples[0] if samples.shape[0] == 1 else samples[channel]
            single = NoiseProfile(
                reference,
                floor_db=profile.floor_db,
                loud_db=profile.loud_db,
                dynamic_range_db=profile.dynamic_range_db,
                coverage=profile.coverage,
            )
        processed[channel] = _gate_channel(single, data[channel], n_fft, strength, mask)
    return processed
