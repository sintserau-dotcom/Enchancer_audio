import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.signal import resample_poly

from core.auto_master import _true_peak_db, auto_master
from shared.audio_io import get_audio_info, load_audio, write_audio


class AutoMasterTests(unittest.TestCase):
    def test_chunked_true_peak_matches_full_oversampling(self):
        rng = np.random.default_rng(731)
        signal = rng.normal(0.0, 0.2, size=(2, 270000)).astype(np.float32)
        # Put a strong transient across the chunk boundary as well as random
        # material, so the overlap/context logic is exercised directly.
        signal[:, 262142:262147] = np.array([
            [0.72, -0.84, 0.91, -0.78, 0.66],
            [-0.69, 0.88, -0.93, 0.81, -0.71],
        ], dtype=np.float32)
        full = resample_poly(signal, up=4, down=1, axis=1)
        expected = 20.0 * np.log10(np.max(np.abs(full)))

        self.assertAlmostEqual(_true_peak_db(signal), expected, places=6)

    def test_music_normalization_hits_target_without_crossing_true_peak_ceiling(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sample_rate = 48000
            time = np.arange(sample_rate * 4) / sample_rate
            tone = (
                0.06 * np.sin(2 * np.pi * 220 * time)
                + 0.025 * np.sin(2 * np.pi * 440 * time)
                + 0.01 * np.sin(2 * np.pi * 880 * time)
            ).astype(np.float32)
            source = root / "quiet_music.wav"
            output = root / "quiet_music_mastered.wav"
            write_audio(source, np.column_stack((tone, tone * 0.95)), sample_rate)

            result = auto_master(source, output, target_lufs=-14.0,
                                 true_peak_ceiling_dbtp=-1.0)

            self.assertTrue(result.target_reached)
            self.assertFalse(result.true_peak_limited)
            self.assertAlmostEqual(result.output_lufs, -14.0, delta=0.25)
            self.assertLessEqual(result.output_true_peak_dbtp, -0.9)
            self.assertEqual(result.channels, 2)
            self.assertEqual(result.sample_rate, sample_rate)
            self.assertEqual(get_audio_info(output).subtype, "PCM_24")
            self.assertEqual(get_audio_info(source).channels, 2)
            self.assertTrue(output.exists())

    def test_mono_input_stays_mono_after_export(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sample_rate = 48000
            time = np.arange(sample_rate * 2) / sample_rate
            mono = (0.04 * np.sin(2 * np.pi * 330 * time)).astype(np.float32)
            source = root / "mono.wav"
            output = root / "mono_mastered.wav"
            write_audio(source, mono, sample_rate)

            result = auto_master(source, output)

            self.assertEqual(result.channels, 1)
            self.assertEqual(get_audio_info(output).channels, 1)
            self.assertEqual(get_audio_info(output).subtype, "PCM_24")
            self.assertTrue(result.target_reached)

    def test_true_peak_safety_wins_when_target_cannot_be_reached_by_gain(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sample_rate = 48000
            time = np.arange(sample_rate * 5) / sample_rate
            bed = 0.015 * np.sin(2 * np.pi * 220 * time)
            stereo = np.column_stack((bed, bed)).astype(np.float32)
            stereo[sample_rate * 2, :] = 0.95
            source = root / "high_crest.wav"
            output = root / "safe_master.wav"
            write_audio(source, stereo, sample_rate)

            result = auto_master(source, output, target_lufs=-14.0,
                                 true_peak_ceiling_dbtp=-1.0)
            rendered, _ = load_audio(output, sr=None, mono=False)

            self.assertTrue(result.true_peak_limited)
            self.assertFalse(result.target_reached)
            self.assertLess(result.output_lufs, result.target_lufs)
            self.assertLessEqual(result.output_true_peak_dbtp, -1.0)
            self.assertLessEqual(float(np.max(np.abs(rendered))), 1.0)

    def test_auto_master_rejects_silent_short_and_surround_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sample_rate = 48000
            silent = root / "silent.wav"
            short = root / "short.wav"
            surround = root / "surround.wav"
            write_audio(silent, np.zeros(sample_rate, dtype=np.float32), sample_rate)
            write_audio(short, np.ones(sample_rate // 5, dtype=np.float32) * 0.1, sample_rate)
            write_audio(surround, np.zeros((sample_rate, 6), dtype=np.float32), sample_rate)

            with self.assertRaisesRegex(ValueError, "Integrated loudness is unavailable"):
                auto_master(silent, root / "silent_out.wav")
            with self.assertRaisesRegex(ValueError, "at least 0.4 seconds"):
                auto_master(short, root / "short_out.wav")
            with self.assertRaisesRegex(ValueError, "supports mono/stereo"):
                auto_master(surround, root / "surround_out.wav")

    def test_auto_master_never_overwrites_input(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.wav"
            write_audio(path, np.ones(48000, dtype=np.float32) * 0.05, 48000)

            with self.assertRaisesRegex(ValueError, "source is never overwritten"):
                auto_master(path, path)

    def test_auto_master_rejects_hard_link_alias_of_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.wav"
            alias = root / "source_alias.wav"
            write_audio(source, np.ones(48000, dtype=np.float32) * 0.05, 48000)
            try:
                os.link(source, alias)
            except OSError as exc:
                self.skipTest(f"Hard links are unavailable: {exc}")

            original_bytes = source.read_bytes()
            with self.assertRaisesRegex(ValueError, "source is never overwritten"):
                auto_master(source, alias)
            self.assertEqual(source.read_bytes(), original_bytes)
            self.assertEqual(alias.read_bytes(), original_bytes)

    def test_cleanup_failure_does_not_fail_a_successful_export(self):
        """On Windows, deleting the temp file can raise PermissionError.

        ``os.replace`` has already moved it away, so ``unlink(missing_ok=True)``
        normally returns silently -- but a file still held open raises
        PermissionError rather than FileNotFoundError. That must not turn a
        finished export into an error.
        """
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.wav"
            output = root / "mastered.wav"
            write_audio(source, np.ones(48000, dtype=np.float32) * 0.1, 48000)

            real_unlink = Path.unlink

            def failing_unlink(self, *args, **kwargs):
                raise PermissionError("file is in use by another process")

            with mock.patch.object(Path, "unlink", failing_unlink):
                result = auto_master(source, output)

            self.assertAlmostEqual(result.input_lufs, result.input_lufs)
            self.assertTrue(output.exists())

            # And the helper still removes a real leftover when it can.
            self.assertIs(Path.unlink, real_unlink)

    def test_failed_export_preserves_existing_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.wav"
            output = root / "preserved.wav"
            tone = 0.05 * np.sin(2 * np.pi * 220 * np.arange(48000) / 48000)
            write_audio(source, tone.astype(np.float32), 48000)
            original_bytes = b"previous output must remain intact"
            output.write_bytes(original_bytes)

            with mock.patch(
                    "core.auto_master.get_audio_info",
                    side_effect=RuntimeError("verification failed")):
                with self.assertRaisesRegex(RuntimeError, "verification failed"):
                    auto_master(source, output)

            self.assertEqual(output.read_bytes(), original_bytes)
            self.assertEqual(list(root.glob(".preserved.*.wav")), [])

    def test_invalid_targets_are_rejected_before_export(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.wav"
            write_audio(source, np.ones(48000, dtype=np.float32) * 0.05, 48000)

            with self.assertRaisesRegex(ValueError, "Target loudness"):
                auto_master(source, root / "bad_lufs.wav", target_lufs=-5.0)
            with self.assertRaisesRegex(ValueError, "True-peak ceiling"):
                auto_master(source, root / "bad_peak.wav", true_peak_ceiling_dbtp=0.0)


if __name__ == "__main__":
    unittest.main()
