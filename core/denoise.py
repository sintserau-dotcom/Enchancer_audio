"""Noise-floor profiling and conservative spectral-gate denoising.

The previous implementation ran ``noisereduce`` in non-stationary mode with
smoothed masks and then deliberately mixed 70 % of the original high band back
in. Measurements on real recordings showed that this did not reduce the noise
floor and lowered the signal-to-noise ratio of the result.

This module instead:

* finds quiet time regions (pauses, gaps between phrases) from short-term RMS;
* builds an explicit noise profile from those regions;
* applies *stationary* spectral gating against that profile, which is the
  mode in which ``noisereduce`` measurably lowers the noise floor;
* refuses to guess when the recording has no quiet regions, instead of
  "denoising" dense material and damaging it.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

_FRAME = 2048
_HOP = 512
_MIN_NFFT = 512
_MAX_NFFT = 2048
_MIN_PROFILE_SAMPLES = 4096
# A quiet frame counts as "pause" only when it is at least this far below the
# loud frames. Dense programme material still has *relatively* quiet moments
# (soft passages, filtered breaks) but they carry music, not noise, so a
# smaller gap must not be used to build a noise profile.
_MIN_DYNAMIC_RANGE_DB = 15.0


@dataclass(frozen=True)
class NoiseProfile:
    """Explicit noise estimate taken from quiet regions of the recording."""

    samples: Optional[np.ndarray]
    floor_db: float
    loud_db: float
    dynamic_range_db: float
    coverage: float
    reason: str = ""

    @property
    def detected(self) -> bool:
        return self.samples is not None


def _frame_levels_db(mono, frame=_FRAME, hop=_HOP):
    """Return short-term RMS in dBFS for every analysis frame."""
    if mono.size < frame:
        return np.empty(0, dtype=np.float64)
    count = 1 + (mono.size - frame) // hop
    # Strided view avoids materializing a full (frames x frame) float64 copy
    # for long recordings.
    view = np.lib.stride_tricks.sliding_window_view(mono, frame)[::hop]
    rms = np.sqrt(np.mean(view[:count] ** 2, axis=1) + 1e-24)
    return 20.0 * np.log10(rms + 1e-12)


def _quiet_mask(mono, sample_rate):
    """Return (sample mask, stats) describing detected quiet regions."""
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

    mask = np.zeros(mono.size, dtype=bool)
    for index in quiet_frames:
        start = int(index) * _HOP
        mask[start:min(mono.size, start + _FRAME)] = True

    coverage = float(mask.sum()) / float(mono.size)
    return mask, {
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
    mask, stats = _quiet_mask(mono, sample_rate)
    if mask is None:
        return NoiseProfile(None, **stats)

    profile = data[:, mask]
    if profile.shape[1] < _MIN_PROFILE_SAMPLES:
        stats = dict(stats)
        stats["reason"] = (
            f"quiet region too short for a noise profile "
            f"({profile.shape[1] / sample_rate:.2f} s)"
        )
        stats["coverage"] = float(mask.sum()) / float(data.shape[1])
        return NoiseProfile(None, **stats)

    return NoiseProfile(
        np.ascontiguousarray(profile, dtype=np.float32),
        floor_db=stats["floor_db"],
        loud_db=stats["loud_db"],
        dynamic_range_db=stats["dynamic_range_db"],
        coverage=stats["coverage"],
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


def reduce_noise(audio, sample_rate, profile, prop_decrease=0.6):
    """Apply stationary spectral gating using an explicit noise profile.

    ``prop_decrease`` is the proportion of the estimated noise floor that is
    attenuated (0 = nothing, 1 = as much as the gate allows). Returns
    channels-first float32 audio with the same shape as ``audio``.
    """
    if not isinstance(profile, NoiseProfile) or not profile.detected:
        raise ValueError("reduce_noise requires a detected noise profile")
    if not np.isfinite(prop_decrease) or not 0.0 <= prop_decrease <= 1.0:
        raise ValueError("prop_decrease must be between 0 and 1")

    try:
        import noisereduce as nr
    except ImportError as exc:  # pragma: no cover - depends on installation
        raise RuntimeError(
            "noisereduce is required for noise reduction; install requirements.txt"
        ) from exc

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
    for channel in range(data.shape[0]):
        reference = samples[0] if samples.shape[0] == 1 else samples[channel]
        processed[channel] = nr.reduce_noise(
            y=data[channel],
            sr=sample_rate,
            stationary=True,
            y_noise=reference,
            prop_decrease=float(prop_decrease),
            n_fft=n_fft,
        )
    return processed.astype(np.float32, copy=False)
