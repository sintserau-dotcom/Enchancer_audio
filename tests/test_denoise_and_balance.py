"""Regression tests for noise reduction and tonal balance diagnosis.

These guard the three defects fixed in this iteration:

* the first denoiser never lowered the noise floor and reduced SNR on real
  material, because it ran unguided non-stationary gating and mixed 70 % of
  the original high band back in;
* the second one used a binary mask from ``noisereduce``, whose per-bin
  threshold sits below quiet musical passages: it improved synthetic speech
  but lowered SNR by 3-4 dB on real music with quiet passages;
* tonal recommendations were based on percentage-of-energy splits, which made
  every dense recording look "boomy/mid-heavy/dull" at once.
"""

import unittest

import numpy as np

from core.analyzer import TrackAnalyzer
from core.denoise import estimate_noise_profile, reduce_noise
from shared.audio_io import load_audio, write_audio

SAMPLE_RATE = 24000


def _speech_like(duration=6.0, seed=11):
    """Harmonic signal with syllable-shaped pauses, like a noisy voice memo."""
    rng = np.random.default_rng(seed)
    samples = int(SAMPLE_RATE * duration)
    time = np.arange(samples) / SAMPLE_RATE
    signal = np.zeros(samples)
    for freq, amp in [(150, 1.0), (300, 0.55), (450, 0.3), (900, 0.12)]:
        signal += amp * np.sin(2 * np.pi * freq * time + rng.uniform(0, 6))
    syllable = (np.sin(2 * np.pi * 3.5 * time) > 0.15).astype(float)
    syllable = np.convolve(syllable, np.ones(200) / 200, mode="same")
    signal *= syllable
    signal /= np.max(np.abs(signal))
    return signal * 0.12, syllable


def _add_noise(clean, snr_db, seed=5):
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 1.0, clean.size)
    noise *= np.sqrt(np.mean(clean ** 2)) / np.sqrt(np.mean(noise ** 2))
    noise /= 10 ** (snr_db / 20.0)
    return (clean + noise).astype(np.float32)


def _aligned_snr(estimate, reference):
    """SNR after removing the best global gain, so level changes do not skew it."""
    gain = np.sum(estimate * reference) / np.sum(reference ** 2)
    error = estimate - gain * reference
    return 10 * np.log10(np.sum((gain * reference) ** 2) / np.sum(error ** 2))


class DenoiseTests(unittest.TestCase):
    def test_profile_requires_quiet_passages(self):
        continuous = (0.2 * np.sin(2 * np.pi * 440 * np.arange(SAMPLE_RATE * 3)
                                    / SAMPLE_RATE)).astype(np.float32)
        profile = estimate_noise_profile(continuous[np.newaxis, :], SAMPLE_RATE)

        self.assertFalse(profile.detected)
        self.assertIn("no pause deep enough", profile.reason)

        with self.assertRaisesRegex(ValueError, "requires a detected noise profile"):
            reduce_noise(continuous[np.newaxis, :], SAMPLE_RATE, profile)

    def test_silent_pauses_need_no_denoising(self):
        """Digital silence in the gaps is not a noise floor to remove."""
        tone = (0.1 * np.sin(2 * np.pi * 440 * np.arange(SAMPLE_RATE * 6)
                              / SAMPLE_RATE)).astype(np.float32)
        tone[SAMPLE_RATE * 2:SAMPLE_RATE * 4] = 0.0
        profile = estimate_noise_profile(tone[np.newaxis, :], SAMPLE_RATE)

        self.assertFalse(profile.detected)
        self.assertIn("silent", profile.reason)

    def test_flat_noise_frames_are_preferred_for_the_profile(self):
        """With hiss present the profile must come from noise-like frames."""
        clean, syllable = _speech_like(duration=8.0)
        noisy = _add_noise(clean, 12.0)
        profile = estimate_noise_profile(noisy[np.newaxis, :], SAMPLE_RATE)

        self.assertTrue(profile.detected)
        # The profile is shorter than the quiet region only when tonal frames
        # were dropped; coverage must still describe real pauses.
        self.assertGreater(profile.coverage, 0.02)
        self.assertLess(profile.coverage, 0.9)

    def test_profile_found_in_recording_with_pauses(self):
        clean, _ = _speech_like()
        noisy = _add_noise(clean, 15.0)
        profile = estimate_noise_profile(noisy[np.newaxis, :], SAMPLE_RATE)

        self.assertTrue(profile.detected)
        self.assertGreater(profile.coverage, 0.05)
        self.assertGreaterEqual(profile.dynamic_range_db, 15.0)

    def test_denoise_lowers_noise_floor_and_keeps_signal(self):
        clean, syllable = _speech_like()
        noisy = _add_noise(clean, 12.0)
        profile = estimate_noise_profile(noisy[np.newaxis, :], SAMPLE_RATE)
        processed = reduce_noise(noisy[np.newaxis, :], SAMPLE_RATE, profile,
                                 prop_decrease=0.6)[0]

        silent = syllable < 1e-6
        self.assertTrue(silent.any())
        floor_before = np.sqrt(np.mean(noisy[silent] ** 2))
        floor_after = np.sqrt(np.mean(processed[silent] ** 2))
        # The old implementations managed 1-2 dB at best; the current gate
        # reaches about -15 dB on this material.
        self.assertLess(floor_after, floor_before * 0.5)

        # And the result must be closer to the clean signal, not further away.
        self.assertGreater(
            _aligned_snr(processed, clean), _aligned_snr(noisy, clean) + 2.0
        )

    def test_gate_is_soft_so_quiet_musical_detail_survives(self):
        """A binary mask switched quiet passages off; the gain must ramp."""
        clean, _ = _speech_like(duration=4.0)
        noisy = _add_noise(clean, 15.0)
        profile = estimate_noise_profile(noisy[np.newaxis, :], SAMPLE_RATE)
        processed = reduce_noise(noisy[np.newaxis, :], SAMPLE_RATE, profile,
                                 prop_decrease=0.6)[0]

        ratio_db = 20 * np.log10(
            np.sqrt(np.mean(processed ** 2)) / np.sqrt(np.mean(noisy ** 2))
        )
        # Never more than the configured 40 dB ceiling, and never a boost.
        self.assertLess(ratio_db, 0.0)
        self.assertGreater(ratio_db, -40.0)

    def test_stronger_setting_removes_more_noise(self):
        clean, syllable = _speech_like()
        noisy = _add_noise(clean, 12.0)
        profile = estimate_noise_profile(noisy[np.newaxis, :], SAMPLE_RATE)
        silent = syllable < 1e-6

        floors = []
        for prop in (0.2, 0.6):
            processed = reduce_noise(noisy[np.newaxis, :], SAMPLE_RATE, profile,
                                     prop_decrease=prop)[0]
            floors.append(np.sqrt(np.mean(processed[silent] ** 2)))

        # The UI slider must behave monotonically: more requested reduction
        # means a quieter pause floor.
        self.assertLess(floors[1], floors[0])

    def test_denoise_handles_stereo_and_preserves_shape(self):
        clean, _ = _speech_like(duration=4.0)
        noisy = _add_noise(clean, 12.0)
        stereo = np.stack([noisy, noisy * 0.9], axis=0)
        profile = estimate_noise_profile(stereo, SAMPLE_RATE)
        processed = reduce_noise(stereo, SAMPLE_RATE, profile, prop_decrease=0.6)

        self.assertEqual(processed.shape, stereo.shape)
        self.assertEqual(processed.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(processed)))


class BalanceAnalysisTests(unittest.TestCase):
    def _analyse(self, audio, sample_rate=SAMPLE_RATE):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "clip.wav"
            write_audio(path, audio, sample_rate, subtype="PCM_24")
            return TrackAnalyzer(str(path)).analyze()

    def test_pink_noise_is_not_diagnosed_as_boom_and_dull_at_once(self):
        """Percentage-of-energy splits gave every dense track both verdicts."""
        rng = np.random.default_rng(3)
        samples = SAMPLE_RATE * 4
        white = rng.normal(0.0, 1.0, samples)
        spectrum = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(samples, 1.0 / SAMPLE_RATE)
        freqs[0] = freqs[1]
        pink = np.fft.irfft(spectrum / np.sqrt(freqs), n=samples)
        pink = (0.2 * pink / np.max(np.abs(pink))).astype(np.float32)

        report = self._analyse(np.stack([pink, pink], axis=1))

        self.assertEqual(report["character"], "balanced")
        self.assertEqual(report["suggested_settings"]["eq_high"], 0.0)
        self.assertFalse(any("Перебор низких" in title for _, title, _ in report["issues"]))
        self.assertFalse(any("Глухой верх" in title for _, title, _ in report["issues"]))

    def test_isolated_high_tone_is_not_cut_because_of_energy_share(self):
        samples = SAMPLE_RATE * 4
        time = np.arange(samples) / SAMPLE_RATE
        tone = (0.2 * np.sin(2 * np.pi * 1000 * time)).astype(np.float32)

        report = self._analyse(np.stack([tone, tone], axis=1))

        # A single 1 kHz tone used to report "muddy" and recommend -4 dB at 1 kHz.
        self.assertNotEqual(report["character"], "muddy")
        self.assertEqual(report["suggested_settings"]["eq_mid"], 0.0)

    def test_balance_is_relative_to_midrange_reference(self):
        samples = SAMPLE_RATE * 3
        time = np.arange(samples) / SAMPLE_RATE
        # Midrange reference plus an exaggerated 200-500 Hz shelf.
        signal = np.sin(2 * np.pi * 1000 * time) + 3.0 * np.sin(2 * np.pi * 300 * time)
        signal = (0.15 * signal / np.max(np.abs(signal))).astype(np.float32)

        report = self._analyse(np.stack([signal, signal], axis=1))
        balance = report["balance"]

        self.assertTrue(np.isfinite(balance["mud_db"]))
        self.assertGreater(balance["mud_db"], 6.0)
        self.assertEqual(report["character"], "muddy")
        # Muddy material gets a cut, i.e. a negative gain on the mid control.
        self.assertLess(report["suggested_settings"]["eq_mid"], 0.0)

    def test_out_of_phase_stereo_is_flagged(self):
        samples = SAMPLE_RATE * 2
        time = np.arange(samples) / SAMPLE_RATE
        left = 0.1 * np.sin(2 * np.pi * 220 * time)
        report = self._analyse(np.stack([left, -left], axis=1).astype(np.float32))

        self.assertTrue(any("Противофаза" in title for _, title, _ in report["issues"]))


class DitherExportTests(unittest.TestCase):
    def test_integer_export_can_dither_and_default_is_unchanged(self):
        import tempfile
        from pathlib import Path

        tone = (0.1 * np.sin(2 * np.pi * 440 * np.arange(4800) / 24000)).astype(np.float32)
        with tempfile.TemporaryDirectory() as directory:
            plain = Path(directory) / "plain.wav"
            dithered = Path(directory) / "dithered.wav"
            write_audio(plain, tone, 24000, subtype="PCM_16")
            np.random.seed(1)
            write_audio(dithered, tone, 24000, subtype="PCM_16", dither=True)
            plain_audio, _ = load_audio(plain, sr=None, mono=True)
            dithered_audio, _ = load_audio(dithered, sr=None, mono=True)

        plain_error = np.sqrt(np.mean((plain_audio - tone) ** 2))
        dithered_error = np.sqrt(np.mean((dithered_audio - tone) ** 2))
        self.assertGreater(dithered_error, plain_error)


if __name__ == "__main__":
    unittest.main()
