"""ITU-R BS.1770 / EBU R 128 loudness measurements."""

import numpy as np
import pyloudnorm as pyln


def measure_loudness(audio, sample_rate):
    """Return ``(integrated_lufs, loudness_range_lu)`` for mono/stereo audio.

    Integrated loudness needs at least one 400 ms block. EBU loudness range
    uses 3 s short-term blocks, so it is reported only for clips at least 3 s
    long. Multichannel audio is intentionally not guessed: channel layouts (in
    particular LFE) must be known to apply the correct BS.1770 weights.
    Unsupported or too-short measurements are returned as ``nan``.

    ``audio`` is samples-first, with shape ``(samples,)`` or
    ``(samples, channels)``.
    """
    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim == 1:
        samples = samples[:, np.newaxis]
    if samples.ndim != 2:
        raise ValueError("audio must have shape (samples,) or (samples, channels)")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")

    duration = samples.shape[0] / float(sample_rate)
    if samples.shape[1] not in (1, 2) or duration < 0.4:
        return float("nan"), float("nan")

    meter = pyln.Meter(sample_rate)
    try:
        integrated_lufs = float(meter.integrated_loudness(samples))
    except (ValueError, ZeroDivisionError, FloatingPointError):
        integrated_lufs = float("nan")

    loudness_range_lu = float("nan")
    if duration >= 3.0:
        try:
            loudness_range_lu = float(meter.loudness_range(samples))
        except (ValueError, ZeroDivisionError, FloatingPointError):
            pass

    return integrated_lufs, loudness_range_lu
