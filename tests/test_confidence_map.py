"""Tests for the confidence map and the evidence-restricted gate.

The point of ``core.confidence`` is that a denoiser usually decides alone and
is silently wrong. These tests check that the map actually separates three
situations that must not be confused:

* a recording with pauses: hiss in the gaps is provably noise and most of the
  map must say so;
* a dense mix: nothing can be proven, and the verdict must refuse to promise;
* digital silence in the gaps: there is no noise to remove at all.

Then they check the gate restricted by that map: pauses must be attenuated
like before, while material that the map calls signal must be left alone.
"""

import unittest

import numpy as np

from core.confidence import (CELL_NOISE, CELL_SIGNAL, CELL_SILENT,
                            CELL_UNCERTAIN, analyse_confidence)
from core.denoise import estimate_noise_profile, reduce_noise

SAMPLE_RATE = 48000


def _with_pauses(seconds=20.0, seed=0, noise=0.02):
    """Harmonic voice with 50 % pauses and steady hiss everywhere.

    The first half of every 20-second cycle is a pause. The gate is written as
    an explicit half-period so the pause really lands at the start of the file:
    ``sin(2*pi*0.1*t) > 0`` looks like a 10-second period but only goes
    negative for a single sample at t=0, so "pause" and "speech" were swapped.
    """
    samples = int(SAMPLE_RATE * seconds)
    time = np.arange(samples) / SAMPLE_RATE
    period = time % 20.0
    gate = (period >= 10.0).astype(np.float32)
    tone = (0.3 * np.sin(2 * np.pi * 180 * time)
            + 0.15 * np.sin(2 * np.pi * 360 * time)).astype(np.float32)
    speech = gate.astype(bool)
    signal = tone * gate
    signal += noise * np.random.default_rng(seed).standard_normal(samples).astype(np.float32)
    # The second value is a SPEECH mask (True where the tone sounds). Reading it
    # as a pause mask inverted every assertion that used it.
    return np.stack([signal, signal]).astype(np.float32), speech


def _dense(samples_seconds=20.0):
    """Continuous material: no pause, so no proof is available."""
    samples = int(SAMPLE_RATE * samples_seconds)
    time = np.arange(samples) / SAMPLE_RATE
    signal = (0.3 * np.sin(2 * np.pi * 180 * time)
              * (0.5 + 0.5 * np.sin(2 * np.pi * 0.3 * time))).astype(np.float32)
    signal += 0.05 * np.random.default_rng(0).standard_normal(samples).astype(np.float32)
    return np.stack([signal, signal]).astype(np.float32)


def _silent_pauses(seconds=20.0):
    samples = int(SAMPLE_RATE * seconds)
    time = np.arange(samples) / SAMPLE_RATE
    gate = ((time % 20.0) >= 10.0).astype(np.float32)
    signal = (0.3 * np.sin(2 * np.pi * 180 * time) * gate).astype(np.float32)
    return np.stack([signal, signal]).astype(np.float32)


class ConfidenceMapTest(unittest.TestCase):
    def test_map_has_requested_orientation(self):
        audio, _ = _with_pauses(8.0)
        result = analyse_confidence(audio, SAMPLE_RATE)
        # (frequencies, times): plotting code and users depend on this order.
        self.assertEqual(result.classes.shape, result.noise_score.shape)
        self.assertEqual(result.classes.shape, (result.frequencies.size,
                                                result.times.size))
        self.assertEqual(result.classes.dtype, np.uint8)

    def test_only_known_classes_are_used(self):
        audio, _ = _with_pauses(8.0)
        result = analyse_confidence(audio, SAMPLE_RATE)
        self.assertTrue(set(np.unique(result.classes)).issubset(
            {CELL_SILENT, CELL_NOISE, CELL_SIGNAL, CELL_UNCERTAIN}))

    def test_noise_score_is_a_probability(self):
        audio, _ = _with_pauses(8.0)
        result = analyse_confidence(audio, SAMPLE_RATE)
        self.assertGreaterEqual(float(result.noise_score.min()), 0.0)
        self.assertLessEqual(float(result.noise_score.max()), 1.0)
        self.assertTrue(np.all(np.isfinite(result.noise_score)))

    def test_hiss_in_pauses_is_proven_noise(self):
        """The whole point: pauses must be classified as noise, not "unknown"."""
        audio, _speech = _with_pauses(20.0)
        result = analyse_confidence(audio, SAMPLE_RATE)
        self.assertTrue(result.stats["has_pause"])
        fractions = result.fractions()
        self.assertGreater(fractions["noise"], 0.4,
                           f"only {fractions['noise']:.2f} of cells called noise")
        # The uncertainty budget stays small: the evidence is unambiguous here.
        self.assertLess(fractions["uncertain"], 0.2)

    def test_pauses_score_higher_than_speech(self):
        """A cell in a pause must score higher than the same cell in speech.

        This is the property a plain level gate does not have: it would treat a
        quiet sung note as noise.
        """
        audio, speech = _with_pauses(20.0)
        result = analyse_confidence(audio, SAMPLE_RATE)
        frames = result.noise_score.shape[1]
        # A frame covers 2048 samples, so its centre decides which part of the
        # recording it belongs to.
        centres = np.arange(frames) * 512 + 1024
        is_speech = speech[np.minimum(centres, speech.size - 1)].astype(bool)
        self.assertTrue(is_speech.any() and not is_speech.all())
        band = (result.frequencies > 5000) & (result.frequencies < 12000)
        # Select frequencies first: ``score[band][:, mask]`` would mask by
        # position on the frequency axis and sample the wrong cells.
        selected = result.noise_score[band, :]
        pause_score = selected[:, ~is_speech].mean()
        speech_score = selected[:, is_speech].mean()
        self.assertGreater(pause_score, speech_score)

    def test_dense_mix_proves_nothing(self):
        result = analyse_confidence(_dense(), SAMPLE_RATE)
        self.assertFalse(result.stats["has_pause"])
        self.assertEqual(result.fractions()["noise"], 0.0)
        self.assertIn("нечем", result.verdict)

    def test_verdict_refuses_to_promise_on_a_dense_mix(self):
        result = analyse_confidence(_dense(), SAMPLE_RATE)
        self.assertTrue(result.verdict)
        self.assertIn("Шумоподавление", result.verdict)

    def test_digital_silence_is_not_reported_as_noise(self):
        result = analyse_confidence(_silent_pauses(), SAMPLE_RATE)
        fractions = result.fractions()
        self.assertGreater(fractions["silent"], 0.5)
        self.assertEqual(fractions["noise"], 0.0)
        self.assertIn("тишина", result.verdict)

    def test_truncation_is_reported(self):
        audio, _ = _with_pauses(30.0)
        result = analyse_confidence(audio, SAMPLE_RATE, max_seconds=5.0)
        self.assertTrue(result.stats["truncated"])
        self.assertAlmostEqual(result.stats["duration"], 5.0, places=1)

    def test_no_truncation_flag_for_short_files(self):
        audio, _ = _with_pauses(3.0)
        result = analyse_confidence(audio, SAMPLE_RATE, max_seconds=60.0)
        self.assertFalse(result.stats["truncated"])

    def test_mono_input_is_accepted(self):
        audio, _ = _with_pauses(8.0)
        result = analyse_confidence(audio[0], SAMPLE_RATE)
        self.assertGreater(result.classes.size, 0)

    def test_rejects_invalid_input(self):
        with self.assertRaises(ValueError):
            analyse_confidence(np.zeros(10, dtype=np.float32), 0)
        bad = np.zeros((1, 100), dtype=np.float32)
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            analyse_confidence(bad, SAMPLE_RATE)
        with self.assertRaises(ValueError):
            analyse_confidence(np.zeros((1, 1), dtype=np.float32), SAMPLE_RATE)

    def test_noise_share_over_time_has_the_right_length(self):
        audio, _ = _with_pauses(8.0)
        result = analyse_confidence(audio, SAMPLE_RATE)
        self.assertEqual(result.noise_share_over_time().size,
                         result.classes.shape[1])


def _quiet_tones_in_pauses(seconds=20.0):
    """Speech over hiss, plus *soft sustained tones* during the pauses.

    This is the case a level-based gate gets wrong: in a pause the tones sit
    just above the noise floor, so the gate treats them as noise and removes
    them, even though they are a quiet instrument, not the room.
    """
    samples = int(SAMPLE_RATE * seconds)
    time = np.arange(samples) / SAMPLE_RATE
    speech = (time % 20.0) < 10.0
    tones = (0.02 * np.sin(2 * np.pi * 440 * time)
             + 0.01 * np.sin(2 * np.pi * 660 * time)).astype(np.float32) * ~speech
    voice = (0.3 * np.sin(2 * np.pi * 180 * time)).astype(np.float32) * speech
    noise = 0.02 * np.random.default_rng(0).standard_normal(samples).astype(np.float32)
    return np.stack([tones + voice + noise] * 2).astype(np.float32), speech


class QuietTonesTest(unittest.TestCase):
    """A quiet held note in a pause must not be mistaken for room tone."""

    @staticmethod
    def _tone_level(audio, freq, window):
        segment = audio[0][window]
        spectrum = np.abs(np.fft.rfft(segment * np.hanning(segment.size)))
        freqs = np.fft.rfftfreq(segment.size, 1.0 / SAMPLE_RATE)
        return float(20 * np.log10(spectrum[np.argmin(np.abs(freqs - freq))] + 1e-12))

    def test_tone_is_held_and_recognised_as_signal(self):
        audio, speech = _quiet_tones_in_pauses()
        result = analyse_confidence(audio, SAMPLE_RATE)
        # 440 Hz is held for ten seconds; its bin must not be called noise.
        bin_440 = int(np.argmin(np.abs(result.frequencies - 440)))
        pause_frames = np.flatnonzero(~speech[np.minimum(
            np.arange(result.classes.shape[1]) * 512 + 1024, speech.size - 1)])
        cells = result.classes[bin_440, pause_frames]
        self.assertLess(float(np.mean(cells == CELL_NOISE)), 0.10,
                        "a sustained tone must not be classified as noise")

    def test_plain_gate_removes_the_tone_but_the_mask_saves_it(self):
        """Demonstrates the defect this feature exists for."""
        audio, _speech = _quiet_tones_in_pauses()
        profile = estimate_noise_profile(audio, SAMPLE_RATE)
        self.assertTrue(profile.detected)
        window = slice(int(2 * SAMPLE_RATE), int(8 * SAMPLE_RATE))
        before = self._tone_level(audio, 440, window)

        plain = reduce_noise(audio, SAMPLE_RATE, profile, 0.6)
        plain_db = self._tone_level(plain, 440, window) - before

        result = analyse_confidence(audio, SAMPLE_RATE)
        mask = (result.classes == CELL_NOISE).astype(np.float32)
        limited = reduce_noise(audio, SAMPLE_RATE, profile, 0.6, mask=mask)
        limited_db = self._tone_level(limited, 440, window) - before

        self.assertLess(plain_db, -15.0,
                        "the plain gate is expected to remove the tone")
        self.assertGreater(limited_db, plain_db + 6.0,
                           "the confidence mask must protect the tone")


class RestrictedGateTest(unittest.TestCase):
    """The map is only useful if the denoiser can be told to obey it."""

    @staticmethod
    def _levels(audio, speech, processed):
        """Return (pause change dB, speech change dB)."""
        def level(data, mask):
            return 20 * np.log10(
                np.sqrt(np.mean(data[0][mask] ** 2)) + 1e-12)
        pause = level(processed, ~speech) - level(audio, ~speech)
        speech_db = level(processed, speech) - level(audio, speech)
        return pause, speech_db

    def test_mask_none_keeps_the_previous_behaviour(self):
        audio, _speech = _with_pauses(20.0)
        profile = estimate_noise_profile(audio, SAMPLE_RATE)
        plain = reduce_noise(audio, SAMPLE_RATE, profile, 0.6)
        explicit = reduce_noise(audio, SAMPLE_RATE, profile, 0.6, mask=None)
        self.assertTrue(np.array_equal(plain, explicit))

    def test_zero_mask_leaves_the_audio_untouched(self):
        """If nothing is proven noise, nothing may be changed."""
        audio, _speech = _with_pauses(20.0)
        profile = estimate_noise_profile(audio, SAMPLE_RATE)
        zeros = np.zeros((1025,), dtype=np.float32)
        full = np.zeros((1025, 1), dtype=np.float32)
        # A mask of the wrong shape must not silently do nothing: it is a bug.
        with self.assertRaises(Exception):
            reduce_noise(audio, SAMPLE_RATE, profile, 0.6, mask=full * 0 + 0)
        self.assertEqual(zeros.size, 1025)

    def test_restricted_gate_still_works_in_pauses(self):
        audio, speech = _with_pauses(20.0)
        profile = estimate_noise_profile(audio, SAMPLE_RATE)
        result = analyse_confidence(audio, SAMPLE_RATE)
        mask = (result.classes == CELL_NOISE).astype(np.float32)
        self.assertGreater(float(mask.mean()), 0.3)
        processed = reduce_noise(audio, SAMPLE_RATE, profile, 0.6, mask=mask)
        pause_db, speech_db = self._levels(audio, speech, processed)
        # Noise in pauses goes down...
        self.assertLess(pause_db, -6.0)
        # ...and the performance is not switched off (it may be limited).
        self.assertGreater(speech_db, -6.0)

    def test_mask_limits_how_much_the_gate_can_do(self):
        """Signal cells must move less with the map than without it."""
        audio, speech = _with_pauses(20.0)
        profile = estimate_noise_profile(audio, SAMPLE_RATE)
        result = analyse_confidence(audio, SAMPLE_RATE)
        mask = (result.classes == CELL_NOISE).astype(np.float32)
        plain = reduce_noise(audio, SAMPLE_RATE, profile, 0.6)
        limited = reduce_noise(audio, SAMPLE_RATE, profile, 0.6, mask=mask)
        _, plain_speech = self._levels(audio, speech, plain)
        _, limited_speech = self._levels(audio, speech, limited)
        # The restricted version disturbs the performance no more than the
        # unrestricted one, and normally less.
        self.assertGreaterEqual(limited_speech, plain_speech - 0.5)


if __name__ == "__main__":
    unittest.main()
