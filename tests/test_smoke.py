import sys
import unittest
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.analyzer import TrackAnalyzer
from core.antidetect import AntiDetectProcessor
from core.restorer import AudioRestorer
from shared.audio_io import get_audio_info, load_audio, write_audio


class SmokeTest(unittest.TestCase):
    def test_audio_io_roundtrip(self):
        tmp_dir = ROOT / ".tmp_tests" / "roundtrip"
        shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        path = tmp_dir / "tone.wav"
        sr = 22050
        t = np.linspace(0, 0.2, int(sr * 0.2), endpoint=False)
        tone = 0.1 * np.sin(2 * np.pi * 220 * t)
        write_audio(path, np.stack([tone, tone], axis=1), sr)
        audio, loaded_sr = load_audio(path, sr=None, mono=False)
        info = get_audio_info(path)
        self.assertEqual(loaded_sr, sr)
        self.assertEqual(info.samplerate, sr)
        self.assertEqual(audio.shape[0], 2)

    def test_audio_info_falls_back_to_librosa_for_unsupported_containers(self):
        audio = np.zeros((2, 12), dtype=np.float32)
        with (
            patch("shared.audio_io.sf.info", side_effect=RuntimeError("unsupported")),
            patch("shared.audio_io._load_with_librosa", return_value=(audio, 8000)),
        ):
            info = get_audio_info("track.m4a")

        self.assertEqual(info.format, "M4A")
        self.assertEqual(info.subtype, "UNKNOWN")
        self.assertEqual(info.channels, 2)
        self.assertEqual(info.samplerate, 8000)
        self.assertAlmostEqual(info.duration, 12 / 8000)

    def test_audio_io_preserves_short_multichannel_shape(self):
        tmp_dir = ROOT / ".tmp_tests" / "short_multichannel"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        path = tmp_dir / "short_surround.wav"
        sample_rate = 8000
        # Fewer frames than channels catches ambiguous samples-first/channel-first
        # shape guessing in both the WAV reader and writer.
        samples_first = np.arange(18, dtype=np.float32).reshape(3, 6) / 32.0

        write_audio(path, samples_first, sample_rate)
        loaded, loaded_sr = load_audio(path, sr=None, mono=False)

        self.assertEqual(loaded_sr, sample_rate)
        self.assertEqual(loaded.shape, (6, 3))
        self.assertEqual(get_audio_info(path).channels, 6)
        np.testing.assert_allclose(loaded.T, samples_first, atol=1 / 32768)

    def test_core_pipeline(self):
        tmp_dir = ROOT / ".tmp_tests" / "pipeline"
        shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        inp = tmp_dir / "in.wav"
        out = tmp_dir / "out.wav"
        ad_out = tmp_dir / "ad.wav"
        sr = 22050
        t = np.linspace(0, 0.2, int(sr * 0.2), endpoint=False)
        tone = 0.1 * np.sin(2 * np.pi * 220 * t)
        write_audio(inp, np.stack([tone, tone], axis=1), sr)

        AudioRestorer(str(inp), str(out)).process({
            "noise_reduction": False,
            "gate_enabled": False,
            "deesser": False,
            "eq_bass_gain": 0,
            "eq_mid_gain": 0,
            "eq_high_gain": 0,
            "compressor_threshold": 0,
            "compressor_ratio": 3,
            "output_gain_db": 0.0,
            "reverb_wet": 0.0,
            "reverb_room_size": 0.3,
            "limiter_threshold": -0.5,
        })
        self.assertTrue(out.exists())

        analysis = TrackAnalyzer(str(out)).analyze()
        self.assertIn("issues", analysis)
        self.assertIn("suggested_settings", analysis)

        audio, out_sr = AntiDetectProcessor(str(out)).process({
            "resample": False,
            "micro_pitch": True,
            "micro_tempo": False,
            "analog": False,
            "room_tone": False,
            "stereo_humanize": False,
            "vinyl": False,
            "dither": True,
        })
        write_audio(ad_out, audio, out_sr, subtype="PCM_16")
        self.assertTrue(ad_out.exists())


if __name__ == "__main__":
    unittest.main()
