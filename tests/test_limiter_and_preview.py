"""Regression tests for the preview/export chain and peak limiting.

Three defects are covered:

* the live preview ignored noise reduction, the gate and the de-esser, so it
  sounded different from the exported file;
* ``pedalboard.Limiter`` turned out to be a *normalising* limiter: it applied
  makeup gain that pushed material up to its threshold (+4.2 dB on real
  tracks), so every export was silently re-mastered;
* a noise profile was built by gluing quiet regions into one signal, which put
  hard jumps where pauses met. On a 48 kHz file that inflated the per-bin
  standard deviation to 26 dB and the gate threshold rose so far that nothing
  was attenuated (-1.7 dB instead of -15 dB).
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from core.denoise import estimate_noise_profile, reduce_noise
from core.limiter import peak_limit
from core.realtime_eq import RealtimeEQ


def _speech_like(sample_rate=24000, seconds=12.0, noise_db=-12.0, seed=5):
    """Tone bursts separated by pauses, mixed with white noise."""
    rng = np.random.default_rng(seed)
    time = np.arange(int(sample_rate * seconds)) / sample_rate
    voice = np.zeros_like(time)
    for freq, amp in ((150, 1.0), (300, 0.55), (450, 0.3)):
        voice += amp * np.sin(2 * np.pi * freq * time + rng.uniform(0, 6))
    syllables = (np.sin(2 * np.pi * 3.5 * time) > 0.15).astype(float)
    syllables = np.convolve(syllables, np.ones(200) / 200, mode="same")
    voice *= syllables
    voice /= np.max(np.abs(voice))
    voice *= 0.12
    noise = rng.normal(0, 1, time.size)
    noise *= np.sqrt(np.mean(voice ** 2)) / np.sqrt(np.mean(noise ** 2))
    noise *= 10 ** (noise_db / 20.0)
    return (voice + noise).astype(np.float32), sample_rate


def _pause_rms(audio, sample_rate):
    """RMS of the pauses, computed on the audio's own time base.

    The mask has to follow the actual sample rate: reusing a 24 kHz mask on a
    44.1 kHz signal measures the wrong samples and makes every result look
    identical.
    """
    time = np.arange(audio.size) / sample_rate
    syllables = (np.sin(2 * np.pi * 3.5 * time) > 0.15).astype(float)
    width = max(1, int(200 * sample_rate / 24000))
    syllables = np.convolve(syllables, np.ones(width) / width, mode="same")
    return float(np.sqrt(np.mean(audio[syllables < 1e-6] ** 2)))


class PeakLimiterTest(unittest.TestCase):
    def test_quiet_material_passes_at_unity_gain(self):
        sample_rate = 48000
        tone = (0.05 * np.sin(2 * np.pi * 440
                                * np.arange(sample_rate * 3) / sample_rate))
        limited = peak_limit(tone.astype(np.float32), sample_rate)
        self.assertAlmostEqual(float(np.max(np.abs(limited))),
                               float(np.max(np.abs(tone))), places=4)

    def test_peaks_are_brought_under_the_threshold(self):
        sample_rate = 48000
        loud = (0.98 * np.sin(2 * np.pi * 220
                               * np.arange(sample_rate * 2) / sample_rate))
        limited = peak_limit(loud.astype(np.float32), sample_rate, -0.5)
        self.assertLessEqual(float(np.max(np.abs(limited))),
                             10 ** (-0.5 / 20.0) + 1e-4)

    def test_only_peaks_are_touched(self):
        sample_rate = 48000
        time = np.arange(sample_rate * 2) / sample_rate
        loud_half = 0.95 * np.sin(2 * np.pi * 220 * time)
        quiet_half = 0.02 * np.sin(2 * np.pi * 220 * time)
        signal = np.concatenate([loud_half, quiet_half]).astype(np.float32)
        limited = peak_limit(signal, sample_rate)
        split = loud_half.size
        quiet_out = limited[split:]
        quiet_in = signal[split:]
        self.assertAlmostEqual(float(np.sqrt(np.mean(quiet_out ** 2))),
                               float(np.sqrt(np.mean(quiet_in ** 2))),
                               places=4)

    def test_stereo_image_is_preserved(self):
        sample_rate = 48000
        time = np.arange(sample_rate) / sample_rate
        left = (0.95 * np.sin(2 * np.pi * 220 * time)).astype(np.float32)
        right = left * 0.5
        limited = peak_limit(np.stack([left, right]), sample_rate)
        ratio_in = np.max(np.abs(right)) / np.max(np.abs(left))
        ratio_out = np.max(np.abs(limited[1])) / np.max(np.abs(limited[0]))
        # A shared gain envelope keeps the balance; a little slack covers the
        # interpolated release, which never moves the image audibly.
        self.assertAlmostEqual(float(ratio_out), float(ratio_in), places=2)

    def test_shape_is_preserved(self):
        stereo = np.zeros((2, 1000), dtype=np.float32)
        self.assertEqual(peak_limit(stereo, 48000).shape, (2, 1000))
        mono = np.zeros(1000, dtype=np.float32)
        self.assertEqual(peak_limit(mono, 48000).shape, (1000,))


class NoiseProfileRateTest(unittest.TestCase):
    """The gate must behave the same at every sample rate."""

    @staticmethod
    def _attenuation(sample_rate):
        signal, base_rate = _speech_like()
        time = np.arange(signal.size) / base_rate
        target_time = (np.arange(int(signal.size * sample_rate / base_rate))
                       / sample_rate)
        resampled = np.interp(target_time, time, signal).astype(np.float32)
        profile = estimate_noise_profile(resampled[np.newaxis, :], sample_rate)
        if not profile.detected:
            return None
        reduced = reduce_noise(resampled[np.newaxis, :], sample_rate,
                               profile, 0.6)[0]
        before = _pause_rms(resampled, sample_rate)
        after = _pause_rms(reduced, sample_rate)
        return 20 * np.log10(after / before)

    def test_attenuation_is_similar_across_rates(self):
        results = {}
        for rate in (24000, 44100, 48000):
            attenuation = self._attenuation(rate)
            self.assertIsNotNone(attenuation, f"no profile at {rate} Hz")
            results[rate] = attenuation
        for rate, value in results.items():
            self.assertLess(value, -8.0,
                            f"gate too weak at {rate} Hz: {value:.1f} dB")
        spread = max(results.values()) - min(results.values())
        self.assertLess(spread, 4.0,
                        f"gate depends on sample rate: {results}")

    def test_profile_keeps_individual_frames(self):
        signal, rate = _speech_like()
        profile = estimate_noise_profile(signal[np.newaxis, :], rate)
        self.assertTrue(profile.detected)
        self.assertIsNotNone(profile.frames)
        self.assertEqual(profile.frames.ndim, 3)
        self.assertEqual(profile.frames.shape[0], 1)


class PreviewMatchesExportTest(unittest.TestCase):
    """The preview has to render the same chain as the export."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        signal, rate = _speech_like()
        self.sample_rate = rate
        self.source = str(Path(self._tmp.name) / "in.wav")
        sf.write(self.source, signal, rate, subtype="PCM_24")
        self.eq = RealtimeEQ()
        self.addCleanup(self.eq.cleanup)
        self.eq.load(self.source)

    def _floor(self, path):
        audio, rate = sf.read(path, always_2d=False)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        return _pause_rms(audio, rate)

    def test_preview_applies_noise_reduction(self):
        dry = self._floor(self.eq.render({}))
        wet = self._floor(self.eq.render(
            {"noise_reduction": True, "noise_prop": 0.6}))
        self.assertLess(20 * np.log10(wet / dry), -10.0)

    def test_noise_prop_changes_how_much_is_removed(self):
        light = self._floor(self.eq.render(
            {"noise_reduction": True, "noise_prop": 0.3}))
        strong = self._floor(self.eq.render(
            {"noise_reduction": True, "noise_prop": 1.0}))
        self.assertLess(strong, light)

    def test_preview_and_export_agree(self):
        from core.restorer import AudioRestorer

        exported = str(Path(self._tmp.name) / "out.wav")
        AudioRestorer(self.source, exported).process(
            {"noise_reduction": True, "noise_prop": 0.6},
            output_subtype="PCM_24")
        preview = self._floor(self.eq.render(
            {"noise_reduction": True, "noise_prop": 0.6}))
        export = self._floor(exported)
        self.assertLess(abs(20 * np.log10(preview / export)), 6.0)

    def test_preview_applies_gate(self):
        dry = self._floor(self.eq.render({}))
        gated = self._floor(self.eq.render(
            {"gate_enabled": True, "gate_threshold": -20, "gate_ratio": 4}))
        self.assertLess(20 * np.log10(gated / dry), -5.0)

    def test_export_keeps_loudness(self):
        from core.restorer import AudioRestorer

        exported = str(Path(self._tmp.name) / "flat.wav")
        AudioRestorer(self.source, exported).process({},
                                                     output_subtype="PCM_24")
        source, _ = sf.read(self.source, always_2d=True)
        result, _ = sf.read(exported, always_2d=True)
        delta = 20 * np.log10(
            np.sqrt(np.mean(result ** 2)) / np.sqrt(np.mean(source ** 2)))
        self.assertLess(abs(delta), 1.0,
                        f"export changed loudness by {delta:+.1f} dB")


if __name__ == "__main__":
    unittest.main()
