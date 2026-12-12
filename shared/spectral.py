"""Small, bounded-memory spectral helpers for audio analysis."""

import numpy as np
from scipy import signal


def average_power_spectrum(audio, sample_rate, nperseg=4096):
    """Return Welch-averaged power spectrum for a mono signal.

    Unlike a single ``rfft`` over a long waveform, Welch's method includes the
    whole signal while keeping memory use bounded. ``nperseg`` is reduced for
    short clips so they remain analyzable.
    """
    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim != 1:
        raise ValueError("average_power_spectrum expects a mono 1-D signal")
    if samples.size < 2:
        raise ValueError("Audio must contain at least two samples")
    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive")

    segment_length = min(int(nperseg), samples.size)
    overlap = segment_length // 2
    frequencies, power = signal.welch(
        samples,
        fs=sample_rate,
        window="hann",
        nperseg=segment_length,
        noverlap=overlap,
        detrend="constant",
        scaling="spectrum",
    )
    return frequencies, power
