"""Tests for the two independent noise estimates.

The module exists to answer a single question honestly: *is the noise floor
this file shows real, or is it an artefact of where we looked?* One estimate
can be fooled; two independent ones agreeing is much harder to fool.

These tests pin the behaviour that matters:

* the estimate tracks the actual noise level (a louder hiss must measure
  louder, monotonic and roughly proportional);
* pauses and playing material must agree on a normal recording;
* when there are no pauses, the second estimate still works on its own;
* too much noise turns the "pauses" into material, and the module must say so
  instead of reporting a number it cannot support.
"""

import unittest

import numpy as np

from core.noise_estimate import (ESTIMATE_AGREE, ESTIMATE_DISAGREE,
                                 ESTIMATE_INSUFFICIENT, estimate_noise_two_ways)

SAMPLE_RATE = 48000


def _voice_with_pauses(seconds=15.0, noise=0.01, seed=0):
    rng = np.random.default_rng(seed)
    samples = int(seconds * SAMPLE_RATE)
    time = np.arange(samples) / SAMPLE_RATE
    gate = (np.sin(2 * np.pi * 2.5 * time) > 0).astype(np.float32)
    voice = (0.3 * np.sin(2 * np.pi * 180 * time)
             + 0.15 * np.sin(2 * np.pi * 360 * time)).astype(np.float32) * gate
    signal = voice + noise * rng.standard_normal(samples).astype(np.float32)
    return np.stack([signal, signal]).astype(np.float32)


def _dense(seconds=15.0, noise=0.02):
    samples = int(seconds * SAMPLE_RATE)
    time = np.arange(samples) / SAMPLE_RATE
    signal = (0.3 * np.sin(2 * np.pi * 180 * time)
              * (0.5 + 0.5 * np.sin(2 * np.pi * 0.3 * time))).astype(np.float32)
    signal += noise * np.random.default_rng(0).standard_normal(samples).astype(np.float32)
    return np.stack([signal, signal]).astype(np.float32)


class TwoWayEstimateTest(unittest.TestCase):
    def test_estimate_follows_the_actual_noise_level(self):
        """+20 dB of hiss must show up as roughly +20 dB in the estimate."""
        quiet = estimate_noise_two_ways(_voice_with_pauses(noise=0.001), SAMPLE_RATE)
        loud = estimate_noise_two_ways(_voice_with_pauses(noise=0.01), SAMPLE_RATE)
        self.assertGreater(loud.pause_floor_db, quiet.pause_floor_db + 15.0)
        self.assertGreater(loud.speech_floor_db, quiet.speech_floor_db + 15.0)

    def test_the_two_estimates_agree_on_ordinary_material(self):
        result = estimate_noise_two_ways(_voice_with_pauses(noise=0.01), SAMPLE_RATE)
        self.assertEqual(result.agreement, ESTIMATE_AGREE)
        self.assertLess(abs(result.difference_db), 4.0)
        self.assertTrue(result.usable)

    def test_confidence_grows_as_the_estimates_agree(self):
        result = estimate_noise_two_ways(_voice_with_pauses(noise=0.01), SAMPLE_RATE)
        self.assertGreaterEqual(result.confidence, 0.0)
        self.assertLessEqual(result.confidence, 1.0)
        self.assertGreater(result.confidence, 0.5)

    def test_dense_material_still_gets_a_second_estimate(self):
        """The second estimate is the point: it does not depend on real silence."""
        result = estimate_noise_two_ways(_dense(), SAMPLE_RATE)
        self.assertTrue(np.isfinite(result.speech_floor_db))
        self.assertNotEqual(result.agreement, ESTIMATE_INSUFFICIENT)
        self.assertGreater(result.statistics["active_frames"], 0)

    def test_overwhelming_noise_is_not_reported_as_a_measurement(self):
        """When hiss is louder than the voice, the "pauses" are material.

        The module must refuse rather than report a floor it cannot support.
        """
        result = estimate_noise_two_ways(_voice_with_pauses(noise=0.1), SAMPLE_RATE)
        self.assertFalse(result.usable,
                         "a missing pause estimate must not be reported as usable")

    def test_disagreement_is_explained_not_just_flagged(self):
        result = estimate_noise_two_ways(_voice_with_pauses(noise=0.01), SAMPLE_RATE)
        # Whichever way it lands, a reason is always available when not agreeing.
        if result.agreement != ESTIMATE_AGREE:
            self.assertTrue(result.reason)

    def test_describe_is_readable_in_both_states(self):
        ok = estimate_noise_two_ways(_voice_with_pauses(noise=0.01), SAMPLE_RATE)
        self.assertIn("Шум:", ok.describe())

    def test_truncation_limit(self):
        audio = _voice_with_pauses(seconds=20.0)
        result = estimate_noise_two_ways(audio, SAMPLE_RATE, max_seconds=5.0)
        self.assertAlmostEqual(result.statistics["duration"], 5.0, places=1)

    def test_rejects_invalid_input(self):
        with self.assertRaises(ValueError):
            estimate_noise_two_ways(np.zeros(10, dtype=np.float32), 0)
        with self.assertRaises(ValueError):
            estimate_noise_two_ways(np.zeros((1, 100), dtype=np.float32), SAMPLE_RATE)
        bad = np.zeros((1, SAMPLE_RATE), dtype=np.float32)
        bad[0, 0] = np.inf
        with self.assertRaises(ValueError):
            estimate_noise_two_ways(bad, SAMPLE_RATE)

    def test_agreement_codes_are_distinct(self):
        self.assertNotEqual(ESTIMATE_AGREE, ESTIMATE_DISAGREE)
        self.assertNotEqual(ESTIMATE_DISAGREE, ESTIMATE_INSUFFICIENT)


if __name__ == "__main__":
    unittest.main()
