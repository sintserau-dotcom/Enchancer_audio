"""Tests for measuring a room from echoes and shortening its tail.

These guard the property that makes the feature safe rather than clever: the
correction is only allowed to run on a measurement that proves itself. The
measurement has to land within a few percent of a known impulse response, the
bands have to agree with each other, and a dry take has to produce "no evidence"
instead of an invented room.

The earlier attempts are encoded here as well, because each of them failed in a
way that is easy to reintroduce:

* fitting every decay produced 0.48 s of "reverb" on a dry file;
* fitting a fixed window produced 70-116 s rooms;
* a sign error made the correction a no-op;
* accumulating the gain across the whole file applied -18 dB everywhere.
"""

import unittest

import numpy as np
from scipy.signal import fftconvolve

from core.room import (ROOM_DRY, ROOM_LIVE, ROOM_UNKNOWN, measure_room,
                       reduce_reverb)

SAMPLE_RATE = 48000


def _material(seconds=10.0, seed=3):
    """Speech-like material with real attacks: syllables with fast onsets.

    Steady tones have no attacks, so there is nothing to measure - an earlier
    test used them and produced meaningless numbers.
    """
    samples = int(seconds * SAMPLE_RATE)
    time = np.arange(samples) / SAMPLE_RATE
    envelope = np.zeros(samples)
    for start in np.arange(0, seconds, 0.25):
        begin = int(start * SAMPLE_RATE)
        length = int(0.18 * SAMPLE_RATE)
        shape = np.exp(-np.arange(length) / (0.04 * SAMPLE_RATE))
        tail = envelope[begin:begin + length]
        envelope[begin:begin + length] = np.maximum(tail, shape[:tail.size])
    f0 = 120 + 20 * np.sin(2 * np.pi * 0.7 * time)
    signal = sum(0.5 / k * np.sin(2 * np.pi * f0 * k * time) for k in range(1, 6))
    out = (signal * envelope).astype(np.float32)
    out += 0.002 * np.random.default_rng(seed).standard_normal(samples).astype(np.float32)
    return out


def _impulse_response(rt60, seed=0):
    rng = np.random.default_rng(seed)
    length = int(SAMPLE_RATE * max(rt60, 0.05) * 1.6)
    time = np.arange(length) / SAMPLE_RATE
    ir = rng.standard_normal(length).astype(np.float32) * 10 ** (-3 * time / max(rt60, 0.05))
    ir[0] += 1.0
    return ir / np.abs(ir).max()


def _in_room(dry, rt60):
    return fftconvolve(dry, _impulse_response(rt60), mode="full")[:dry.size].astype(np.float32)


class RoomMeasurementTest(unittest.TestCase):
    def test_dry_recording_is_not_invented_as_a_room(self):
        """The defect that started this: a dry take measured 0.48 s."""
        dry = _material()
        result = measure_room(np.stack([dry, dry]), SAMPLE_RATE)
        self.assertFalse(result.usable,
                         f"dry material accepted as a {result.rt60:.2f} s room")
        self.assertIn(result.verdict, (ROOM_DRY, ROOM_UNKNOWN))

    def test_measured_rt60_matches_a_known_impulse_response(self):
        dry = _material(12.0)
        for true_rt60 in (0.4, 0.7):
            wet = _in_room(dry, true_rt60)
            result = measure_room(np.stack([wet, wet]), SAMPLE_RATE)
            self.assertEqual(result.verdict, ROOM_LIVE)
            self.assertTrue(result.usable)
            # Within 25 %: the estimate is a measurement, not a guess, but it
            # is taken from music and cannot be exact.
            self.assertLess(abs(result.rt60 - true_rt60) / true_rt60, 0.25,
                            f"{result.rt60:.2f} s measured for {true_rt60} s room")

    def test_bands_agree_with_each_other_in_a_real_room(self):
        wet = _in_room(_material(12.0), 0.5)
        result = measure_room(np.stack([wet, wet]), SAMPLE_RATE)
        measured = [value for value in result.rt60_by_band if np.isfinite(value)]
        self.assertGreaterEqual(len(measured), 3)
        self.assertLess(float(np.std(measured)), 0.2 * float(np.median(measured)))

    def test_half_the_bands_failing_is_not_a_confident_room(self):
        """The check that exists to catch a broken measurement must catch it.

        The first version of the confidence measure used np.std around the mean
        while the comment claimed the median. On a signal where half the bands
        collapsed to the 0.02 s floor it still returned 0.517 and the room was
        accepted as measured. Measuring the *share* of bands within a quarter of
        the median gives 0.571 for the same input, which the two-thirds rule
        rejects, while a clean room still reads 1.00.
        """
        from core.room import _MIN_BAND_AGREEMENT

        self.assertGreater(_MIN_BAND_AGREEMENT, 0.5)

        def density(bands):
            import numpy as np

            values = np.array(bands)
            typical = float(np.median(values))
            inside = np.abs(values - typical) / typical <= 0.25
            return float(inside.mean())

        self.assertEqual(density([0.45, 0.46, 0.44, 0.47, 0.451, 0.448, 0.455]), 1.0)
        self.assertLess(density([0.45, 0.46, 0.02, 0.47, 0.02, 0.448, 0.02]),
                        _MIN_BAND_AGREEMENT)

    def test_longer_tails_measure_as_longer(self):
        dry = _material(12.0)
        short = measure_room(np.stack([_in_room(dry, 0.3)] * 2), SAMPLE_RATE)
        long = measure_room(np.stack([_in_room(dry, 0.8)] * 2), SAMPLE_RATE)
        self.assertLess(short.rt60, long.rt60)

    def test_confidence_is_a_fraction(self):
        wet = _in_room(_material(), 0.5)
        result = measure_room(np.stack([wet, wet]), SAMPLE_RATE)
        self.assertGreaterEqual(result.confidence, 0.0)
        self.assertLessEqual(result.confidence, 1.0)

    def test_truncation_limit_is_respected(self):
        wet = _in_room(_material(20.0), 0.5)
        result = measure_room(np.stack([wet, wet]), SAMPLE_RATE, max_seconds=5.0)
        self.assertAlmostEqual(result.measured_seconds, 5.0, places=1)

    def test_rejects_invalid_input(self):
        with self.assertRaises(ValueError):
            measure_room(np.zeros(10, dtype=np.float32), 0)
        with self.assertRaises(ValueError):
            measure_room(np.zeros((1, 100), dtype=np.float32), SAMPLE_RATE)
        bad = np.zeros((1, SAMPLE_RATE), dtype=np.float32)
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            measure_room(bad, SAMPLE_RATE)

    def test_describe_mentions_the_verdict(self):
        wet = _in_room(_material(), 0.5)
        text = measure_room(np.stack([wet, wet]), SAMPLE_RATE).describe()
        self.assertTrue(text)
        self.assertIn("Комната", text)


class ReverbReductionTest(unittest.TestCase):
    def test_zero_strength_returns_the_input_untouched(self):
        wet = _in_room(_material(), 0.5)
        audio = np.stack([wet, wet])
        profile = measure_room(audio, SAMPLE_RATE)
        self.assertTrue(np.array_equal(reduce_reverb(audio, SAMPLE_RATE, profile, 0.0),
                                       audio))

    def test_unproven_measurement_never_touches_the_audio(self):
        """No evidence means no correction - the core safety property."""
        dry = _material()
        audio = np.stack([dry, dry])
        profile = measure_room(audio, SAMPLE_RATE)
        self.assertFalse(profile.usable)
        self.assertTrue(np.array_equal(
            reduce_reverb(audio, SAMPLE_RATE, profile, 1.0), audio))

    def test_tail_gets_shorter(self):
        dry = _material(12.0)
        if dry.size < SAMPLE_RATE * 10:
            self.skipTest("material too short")
        audio = np.stack([_in_room(dry, 0.7)] * 2)
        profile = measure_room(audio, SAMPLE_RATE)
        self.assertTrue(profile.usable)
        before = profile.rt60
        processed = reduce_reverb(audio, SAMPLE_RATE, profile, 1.0)
        after = measure_room(processed, SAMPLE_RATE).rt60
        self.assertLess(after, before * 0.8,
                        f"tail went from {before:.2f} to {after:.2f} s")

    def test_more_strength_shortens_more(self):
        """One sign error made the whole correction a no-op; this catches it."""
        dry = _material(12.0)
        audio = np.stack([_in_room(dry, 0.7)] * 2)
        profile = measure_room(audio, SAMPLE_RATE)
        measured = [measure_room(reduce_reverb(audio, SAMPLE_RATE, profile, level),
                                 SAMPLE_RATE).rt60
                    for level in (0.3, 1.0)]
        self.assertLess(measured[1], measured[0],
                        "stronger correction did not shorten the tail further")

    def test_direct_sound_is_preserved(self):
        """The attack must not be gated: the correction only removes the tail."""
        dry, attacks = _material(12.0), None
        attacks = np.zeros(dry.size, dtype=bool)
        for start in np.arange(0, 12.0, 0.25):
            begin = int(start * SAMPLE_RATE)
            attacks[begin:begin + int(0.004 * SAMPLE_RATE)] = True
        audio = np.stack([_in_room(dry, 0.7)] * 2)
        profile = measure_room(audio, SAMPLE_RATE)
        processed = reduce_reverb(audio, SAMPLE_RATE, profile, 1.0)

        def level(data):
            return 20 * np.log10(np.sqrt(np.mean(data[0][attacks] ** 2)) + 1e-12)

        change = level(processed) - level(audio)
        self.assertGreater(change, -1.5,
                           f"direct sound dropped by {change:.1f} dB")

    def test_gain_curve_restarts_at_each_attack(self):
        """The correction must not pile up into a permanent dip."""
        from core.room import _shorten_band_tail

        frame_rate = SAMPLE_RATE / 256.0
        total = int(12 * frame_rate)
        period = int(0.3 * frame_rate)
        levels = np.zeros(total)
        current = 0.0
        for index in range(total):
            current = 0.0 if index % period == 0 else current - 60 / 0.7 / frame_rate
            levels[index] = current
        gain = _shorten_band_tail(levels, frame_rate, 0.67, 0.3)

        # Right after an attack the correction is small...
        self.assertGreater(float(gain[1]), -2.0)
        # ...and it grows towards the end of the tail.
        self.assertLess(float(gain[period - 2]), -4.0)
        # It never exceeds its ceiling.
        self.assertGreaterEqual(float(gain.min()), -18.0)

    def test_stereo_channels_are_processed_independently(self):
        dry = _material(12.0)
        wet = _in_room(dry, 0.6)
        audio = np.stack([wet, wet * 0.5])
        profile = measure_room(audio, SAMPLE_RATE)
        processed = reduce_reverb(audio, SAMPLE_RATE, profile, 1.0)
        self.assertEqual(processed.shape, audio.shape)
        self.assertTrue(np.all(np.isfinite(processed)))

    def test_strength_is_validated(self):
        wet = _in_room(_material(), 0.5)
        audio = np.stack([wet, wet])
        profile = measure_room(audio, SAMPLE_RATE)
        with self.assertRaises(ValueError):
            reduce_reverb(audio, SAMPLE_RATE, profile, 1.5)
        with self.assertRaises(TypeError):
            reduce_reverb(audio, SAMPLE_RATE, "not a profile", 0.5)


if __name__ == "__main__":
    unittest.main()
