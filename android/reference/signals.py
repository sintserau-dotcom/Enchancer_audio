"""Deterministic signals shared by the Python reference and the Android port.

Two implementations of the same measurement are only comparable if they are
fed identical samples. Generating the signals from a seeded RNG here - and
reproducing the same generator in Kotlin - means a mismatch can only come from
the algorithm, never from a different test signal.

The generator is deliberately simple: nothing here uses a library primitive
whose exact output differs between Python and Kotlin (no `numpy.random`,
no FFT-based filtering, no resampling). Only arithmetic that IEEE-754 pins
down: `sin`, `exp`, powers of two, and a linear congruential generator.
At 48 kHz those operations agree to within a few ULPs, which is far below the
tolerances the measurements are compared with.
"""

import math

__all__ = ["signal_pure_tone", "signal_impulse_train", "signal_silence",
           "signal_speech_like"]

SAMPLE_RATE = 48000


def _lcg(seed: int):
    """A tiny reproducible uniform source: x <- (1103515245 x + 12345) mod 2^31.

    Chosen over `numpy.random` because the Kotlin side can reproduce it exactly
    with 64-bit integers, so "the same noise" means the same numbers rather
    than the same distribution.
    """
    state = seed & 0x7FFFFFFF

    def next_float() -> float:
        nonlocal state
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        return state / 2147483648.0

    return next_float


def signal_pure_tone(frequency=440.0, seconds=2.0, amplitude=0.5,
                     sample_rate=SAMPLE_RATE):
    """A plain sine: the simplest thing whose spectrum is known in advance."""
    count = int(seconds * sample_rate)
    return [amplitude * math.sin(2.0 * math.pi * frequency * n / sample_rate)
            for n in range(count)]


def signal_impulse_train(seconds=6.0, period_seconds=0.5, sample_rate=SAMPLE_RATE):
    """Clicks every half second over silence.

    This is what a room measurement needs: a sharp event and then nothing but
    the room. A steady tone has no attack, so there is no decay to measure -
    an earlier version of the room tests used tones and measured nonsense.
    """
    count = int(seconds * sample_rate)
    period = int(period_seconds * sample_rate)
    out = [0.0] * count
    for start in range(0, count, period):
        for offset in range(min(8, count - start)):
            out[start + offset] = 0.9 if offset == 0 else 0.0
    return out


def signal_silence(seconds=1.0, sample_rate=SAMPLE_RATE):
    return [0.0] * int(seconds * sample_rate)


def signal_speech_like(seconds=12.0, seed=3, sample_rate=SAMPLE_RATE):
    """Syllable-like material with real attacks, from the shared LCG.

    A room measurement needs attacks: a steady tone has no decay to follow, and
    an earlier version of the room tests used tones and measured nonsense.
    The desktop tests build the same idea with numpy's RNG, which cannot be
    reproduced in Kotlin; this version uses the shared generator so both
    platforms can feed the measurement identical samples.
    """
    import numpy as np

    count = int(seconds * sample_rate)
    envelope = np.zeros(count, dtype=np.float64)
    syllable = int(0.18 * sample_rate)
    shape = np.exp(-np.arange(syllable) / (0.04 * sample_rate))
    for start in np.arange(0.0, seconds, 0.25):
        begin = int(start * sample_rate)
        stop = min(begin + syllable, count)
        if stop <= begin:
            continue
        envelope[begin:stop] = np.maximum(envelope[begin:stop], shape[:stop - begin])

    time = np.arange(count) / sample_rate
    f0 = 120.0 + 20.0 * np.sin(2.0 * np.pi * 0.7 * time)
    voice = np.zeros(count, dtype=np.float64)
    for harmonic in range(1, 6):
        voice += 0.5 / harmonic * np.sin(2.0 * np.pi * f0 * harmonic * time)

    # The LCG is still used for the noise floor so Kotlin reproduces it exactly;
    # it is vectorised here only because a per-sample Python loop over 12 s of
    # 48 kHz audio takes minutes, not because the numbers differ.
    state = seed & 0x7FFFFFFF
    noise = np.empty(count, dtype=np.float64)
    for index in range(count):
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        noise[index] = (state / 2147483648.0) * 2.0 - 1.0
    return (voice * envelope + 0.002 * noise).tolist()
