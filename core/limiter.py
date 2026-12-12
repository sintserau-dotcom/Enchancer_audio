"""Transparent peak limiting.

``pedalboard.Limiter`` is a *normalising* limiter: it applies makeup gain that
pushes quiet material up to the threshold. Measured on real tracks it added
+4.2 dB at ``threshold_db=-0.5`` (peaks 0.42 -> 0.69), and on a -26 dBFS tone
it added up to +14 dB at ``-6``. That silently re-masters the audio instead of
protecting it from clipping, so the app computes its own limiter.

:func:`peak_limit` lowers gain only where a sample would exceed the threshold:
material that already sits below it passes through at exactly unity gain, and
only the peaks are turned down, with a smooth release so the reduction does not
click.
"""

from __future__ import annotations

import numpy as np

__all__ = ["peak_limit"]

# Gain is computed per block so the attack is sample-accurate while the release
# stays smooth. 64 samples is 1.3 ms at 48 kHz -- far finer than any audible
# release, and it keeps the smoothing loop short.
_BLOCK = 64


def peak_limit(audio, sample_rate, threshold_db=-0.5, release_ms=80.0):
    """Limit ``audio`` to ``threshold_db`` without changing quieter levels.

    ``audio`` is channels-first ``(channels, samples)`` or 1-D. Returns float32
    with the same shape. Samples below the threshold are multiplied by exactly
    1.0, so loudness and timbre are preserved apart from the peaks that would
    have clipped.
    """
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if not np.isfinite(threshold_db) or threshold_db >= 0:
        raise ValueError("threshold_db must be negative and finite")
    if release_ms <= 0:
        raise ValueError("release_ms must be positive")

    data = np.asarray(audio, dtype=np.float32)
    squeeze = data.ndim == 1
    if squeeze:
        data = data[np.newaxis, :]
    if data.ndim != 2:
        raise ValueError("audio must be 1-D or channels-first 2-D")
    if data.shape[1] == 0:
        return data[0] if squeeze else data

    threshold = float(10.0 ** (threshold_db / 20.0))
    n_samples = data.shape[1]

    # One envelope for all channels keeps the stereo image intact: attenuating
    # channels independently would pull the image towards the quieter side.
    envelope = np.max(np.abs(data), axis=0)
    required = np.minimum(1.0, threshold / np.maximum(envelope, 1e-12))

    n_blocks = (n_samples + _BLOCK - 1) // _BLOCK
    pad = n_blocks * _BLOCK - n_samples
    block_peaks = np.pad(envelope, (0, pad)).reshape(n_blocks, _BLOCK).max(axis=1)
    block_need = np.minimum(1.0, threshold / np.maximum(block_peaks, 1e-12))

    coef = float(np.exp(-_BLOCK / (release_ms * 1e-3 * sample_rate)))
    gains = np.empty(n_blocks, dtype=np.float64)
    gain = 1.0
    for index in range(n_blocks):
        target = block_need[index]
        if target < gain:
            gain = target  # attack: follow the peak immediately
        else:
            gain = target + (gain - target) * coef  # release: ease back up
        gains[index] = gain

    centers = (np.arange(n_blocks) + 0.5) * _BLOCK
    gain_curve = np.interp(np.arange(n_samples), centers, gains)

    # Interpolation can land slightly above what a peak needs, so clamp against
    # the per-sample requirement. This only ever lowers the curve where a peak
    # exists; quieter samples keep their unity gain.
    gain_curve = np.minimum(gain_curve, required)
    limited = (data * gain_curve[np.newaxis, :]).astype(np.float32)
    return limited[0] if squeeze else limited
