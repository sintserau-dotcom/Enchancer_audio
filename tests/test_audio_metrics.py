import shutil
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.analyzer import TrackAnalyzer
from core.antidetect import AntiDetectProcessor
from core.mixer import mix_stems
from core.restorer import AudioRestorer
from core.realtime_eq import RealtimeEQ
from shared.audio_io import get_audio_info, load_audio, write_audio
from shared.loudness import measure_loudness
from shared.spectral import average_power_spectrum


class AudioMetricsTests(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = ROOT / ".tmp_tests" / self._testMethodName
        shutil.rmtree(self.tmp_dir, ignore_errors=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_welch_spectrum_includes_later_sections(self):
        sample_rate = 16000
        duration = 4
        time = np.arange(sample_rate * duration) / sample_rate
        signal = np.zeros_like(time, dtype=np.float32)
        midpoint = len(signal) // 2
        signal[:midpoint] = 0.2 * np.sin(2 * np.pi * 440 * time[:midpoint])
        signal[midpoint:] = 0.2 * np.sin(2 * np.pi * 3000 * time[midpoint:])

        frequencies, power = average_power_spectrum(signal, sample_rate)
        low_peak = power[(frequencies >= 430) & (frequencies <= 450)].max()
        high_peak = power[(frequencies >= 2980) & (frequencies <= 3020)].max()

        self.assertGreater(low_peak, 1e-4)
        self.assertGreater(high_peak, 1e-4)

    def test_loudness_is_standardized_and_short_clips_are_not_guessed(self):
        sample_rate = 48000
        time = np.arange(sample_rate * 4) / sample_rate
        tone = 0.2 * np.sin(2 * np.pi * 1000 * time)
        integrated, lra = measure_loudness(tone, sample_rate)

        self.assertTrue(np.isfinite(integrated))
        self.assertTrue(np.isfinite(lra))
        self.assertGreaterEqual(lra, 0)
        self.assertLess(lra, 5)

        short_integrated, short_lra = measure_loudness(tone[:sample_rate // 5], sample_rate)
        self.assertTrue(np.isnan(short_integrated))
        self.assertTrue(np.isnan(short_lra))

    def test_analyzer_level_metrics_do_not_cancel_out_of_phase_stereo(self):
        sample_rate = 22050
        time = np.arange(sample_rate) / sample_rate
        left = 0.1 * np.sin(2 * np.pi * 440 * time)
        stereo = np.stack((left, -left), axis=1).astype(np.float32)
        path = self.tmp_dir / "antiphase.wav"
        write_audio(path, stereo, sample_rate)

        report = TrackAnalyzer(str(path)).analyze()

        self.assertAlmostEqual(report["peak_db"], -20.0, delta=0.2)
        self.assertAlmostEqual(report["rms_db"], -23.0, delta=0.3)
        self.assertTrue(np.isfinite(report["lufs_integrated"]))
        self.assertTrue(np.isnan(report["loudness_range_lu"]))

    def test_analyzer_does_not_guess_stereo_metrics_for_surround(self):
        sample_rate = 16000
        time = np.arange(sample_rate) / sample_rate
        channels = [
            0.05 * np.sin(2 * np.pi * (200 + 100 * index) * time)
            for index in range(6)
        ]
        path = self.tmp_dir / "surround_analysis.wav"
        write_audio(path, np.column_stack(channels), sample_rate)

        report = TrackAnalyzer(str(path)).analyze()

        self.assertTrue(np.isnan(report["lufs_integrated"]))
        self.assertTrue(np.isnan(report["stereo_width"]))
        self.assertTrue(np.isnan(report["stereo_corr"]))
        self.assertFalse(any("узкое стерео" in title for _, title, _ in report["issues"]))

    def test_analyzer_does_not_suggest_unavailable_high_frequencies(self):
        sample_rate = 8000
        time = np.arange(sample_rate) / sample_rate
        tone = 0.1 * np.sin(2 * np.pi * 1000 * time)
        path = self.tmp_dir / "low_rate.wav"
        write_audio(path, np.column_stack((tone, tone)), sample_rate)

        report = TrackAnalyzer(str(path)).analyze()

        self.assertTrue(np.isnan(report["pct_high"]))
        self.assertTrue(np.isnan(report["balance"]["tilt_db"]))
        self.assertEqual(report["suggested_settings"]["eq_high"], 0)
        self.assertTrue(any("6-12 кГц: н/д" in line
                            for line in report["recommendations"]))

    def test_short_clip_analyzer_uses_adaptive_spectrum(self):
        sample_rate = 22050
        time = np.arange(int(sample_rate * 0.05)) / sample_rate
        tone = 0.1 * np.sin(2 * np.pi * 500 * time)
        path = self.tmp_dir / "short.wav"
        write_audio(path, np.stack((tone, tone), axis=1), sample_rate)

        report = TrackAnalyzer(str(path)).analyze()

        self.assertGreater(report["duration"], 0)
        self.assertTrue(np.isnan(report["lufs_integrated"]))

    def test_mono_processing_preserves_single_channel_outputs(self):
        sample_rate = 22050
        time = np.arange(sample_rate) / sample_rate
        tone = 0.1 * np.sin(2 * np.pi * 440 * time).astype(np.float32)
        source = self.tmp_dir / "mono_in.wav"
        restored = self.tmp_dir / "mono_restored.wav"
        postprocessed = self.tmp_dir / "mono_postprocessed.wav"
        write_audio(source, tone, sample_rate)

        AudioRestorer(str(source), str(restored)).process({
            "noise_reduction": False,
            "gate_enabled": False,
            "deesser": False,
            "compressor_threshold": 0,
            "output_gain_db": 0,
            "reverb_wet": 0,
            "limiter_threshold": 0,
        })
        audio, out_sr = AntiDetectProcessor(str(source)).process({
            "resample": False,
            "micro_pitch": False,
            "micro_tempo": False,
            "analog": False,
            "room_tone": False,
            "stereo_humanize": True,
            "vinyl": False,
            "dither": False,
        })
        write_audio(postprocessed, audio, out_sr)
        preview_engine = RealtimeEQ()
        preview_engine.load(source)
        self.addCleanup(preview_engine.cleanup)
        preview = preview_engine.render({
            "compressor_threshold": 0,
            "reverb_wet": 0,
            "limiter_threshold": 0,
        })

        self.assertEqual(get_audio_info(restored).channels, 1)
        self.assertEqual(get_audio_info(postprocessed).channels, 1)
        self.assertEqual(get_audio_info(preview).channels, 1)
        self.assertEqual(audio.shape, (sample_rate, 1))

    def test_antidetect_full_effect_chain_runs_with_pinned_dependencies(self):
        sample_rate = 22050
        time = np.arange(sample_rate * 2) / sample_rate
        tone = 0.1 * np.sin(2 * np.pi * 440 * time).astype(np.float32)
        source = self.tmp_dir / "postprocess_full_chain.wav"
        write_audio(source, np.column_stack((tone, tone * 0.98)), sample_rate)
        processor = AntiDetectProcessor(str(source))

        original_length = processor.audio.shape[1]
        processor.resample_chain(intermediate_sr=48000)
        self.assertEqual(processor.audio.shape[1], original_length)

        audio, output_sr = processor.process({
            "resample": True,
            "micro_pitch": True,
            "pitch_cents": 3,
            "micro_tempo": True,
            "tempo_factor": 0.999,
            "analog": True,
            "warmth": 0.15,
            "analog_noise": -72,
            "room_tone": True,
            "room_level": -65,
            "stereo_humanize": True,
            "vinyl": True,
            "dither": True,
        })

        self.assertEqual(output_sr, sample_rate)
        self.assertEqual(audio.ndim, 2)
        self.assertEqual(audio.shape[1], 2)
        self.assertGreater(audio.shape[0], 0)
        self.assertTrue(np.isfinite(audio).all())

    def test_restorer_full_effect_chain_runs(self):
        sample_rate = 22050
        time = np.arange(sample_rate) / sample_rate
        rng = np.random.default_rng(123)
        tone = (0.1 * np.sin(2 * np.pi * 440 * time) +
                0.005 * rng.standard_normal(time.size)).astype(np.float32)
        source = self.tmp_dir / "restorer_full_chain_in.wav"
        output = self.tmp_dir / "restorer_full_chain_out.wav"
        write_audio(source, np.column_stack((tone, tone * 0.98)), sample_rate)

        AudioRestorer(str(source), str(output)).process({
            "noise_reduction": True,
            "noise_prop": 0.2,
            "gate_enabled": True,
            "gate_threshold": -60,
            "gate_ratio": 2,
            "deesser": True,
            "eq_bass_gain": 1,
            "eq_mid_gain": -1,
            "eq_high_gain": 1,
            "compressor_threshold": -18,
            "compressor_ratio": 3,
            "output_gain_db": -2,
            "reverb_wet": 0.15,
            "reverb_room_size": 0.3,
            "limiter_threshold": -1,
        })

        rendered, rendered_sr = load_audio(output, sr=None, mono=False)
        self.assertEqual(rendered_sr, sample_rate)
        self.assertEqual(rendered.shape[0], 2)
        self.assertTrue(np.isfinite(rendered).all())

    def test_restorer_can_export_pcm24_for_high_quality_intermediate(self):
        sample_rate = 22050
        time = np.arange(sample_rate) / sample_rate
        tone = 0.1 * np.sin(2 * np.pi * 440 * time).astype(np.float32)
        source = self.tmp_dir / "restorer_pcm24_in.wav"
        output = self.tmp_dir / "restorer_pcm24_out.wav"
        write_audio(source, tone, sample_rate)

        AudioRestorer(str(source), str(output)).process(
            {
                "noise_reduction": False,
                "gate_enabled": False,
                "deesser": False,
                "compressor_threshold": 0,
                "output_gain_db": 0,
                "reverb_wet": 0,
                "limiter_threshold": 0,
            },
            output_subtype="PCM_24",
        )

        self.assertEqual(get_audio_info(output).subtype, "PCM_24")

    def test_restorer_output_gain_is_applied_in_decibels(self):
        sample_rate = 22050
        time = np.arange(sample_rate) / sample_rate
        tone = 0.1 * np.sin(2 * np.pi * 440 * time)
        source = self.tmp_dir / "gain_in.wav"
        output = self.tmp_dir / "gain_out.wav"
        write_audio(source, np.column_stack((tone, tone)), sample_rate)

        AudioRestorer(str(source), str(output)).process({
            "noise_reduction": False,
            "gate_enabled": False,
            "deesser": False,
            "eq_bass_gain": 0,
            "eq_mid_gain": 0,
            "eq_high_gain": 0,
            "compressor_threshold": 0,
            "output_gain_db": 6.0,
            "reverb_wet": 0,
            "limiter_threshold": 0,
        })
        rendered, _ = load_audio(output, sr=None, mono=True)
        gain_db = 20 * np.log10(np.sqrt(np.mean(rendered ** 2)) /
                                np.sqrt(np.mean(tone ** 2)))

        self.assertAlmostEqual(float(gain_db), 6.0, delta=0.15)

    def test_realtime_eq_uses_same_output_gain_control(self):
        sample_rate = 22050
        time = np.arange(sample_rate) / sample_rate
        tone = 0.1 * np.sin(2 * np.pi * 440 * time)
        source = self.tmp_dir / "preview_in.wav"
        write_audio(source, np.column_stack((tone, tone)), sample_rate)
        engine = RealtimeEQ()
        engine.load(source)
        self.addCleanup(engine.cleanup)

        preview_path = engine.render({
            "compressor_threshold": 0,
            "output_gain_db": 6.0,
            "reverb_wet": 0,
            "limiter_threshold": 0,
        })
        rendered, _ = load_audio(preview_path, sr=None, mono=True)
        gain_db = 20 * np.log10(np.sqrt(np.mean(rendered ** 2)) /
                                np.sqrt(np.mean(tone ** 2)))

        self.assertAlmostEqual(float(gain_db), 6.0, delta=0.15)
        self.assertTrue(Path(preview_path).exists())
        engine.cleanup()
        self.assertFalse(Path(preview_path).exists())

    def test_realtime_eq_full_preview_chain_renders_and_cleans_up(self):
        sample_rate = 22050
        time = np.arange(sample_rate) / sample_rate
        tone = 0.08 * np.sin(2 * np.pi * 440 * time)
        source = self.tmp_dir / "preview_full_chain_in.wav"
        write_audio(source, np.column_stack((tone, tone)), sample_rate)
        engine = RealtimeEQ()
        engine.load(source)
        self.addCleanup(engine.cleanup)

        preview_path = engine.render({
            "eq_bass_gain": 1.0,
            "eq_mid_gain": -1.0,
            "eq_high_gain": 1.0,
            "compressor_threshold": -18.0,
            "compressor_ratio": 3.0,
            "output_gain_db": 0.0,
            "reverb_wet": 0.1,
            "reverb_room_size": 0.3,
            "limiter_threshold": -1.0,
        })
        rendered, rendered_sr = load_audio(preview_path, sr=None, mono=False)

        self.assertEqual(rendered_sr, 44100)
        self.assertEqual(rendered.shape[0], 2)
        self.assertTrue(np.isfinite(rendered).all())
        self.assertTrue(Path(preview_path).exists())
        engine.cleanup()
        self.assertFalse(Path(preview_path).exists())

    def test_restorer_rejects_surround_instead_of_dropping_channels(self):
        sample_rate = 8000
        audio = np.zeros((sample_rate, 6), dtype=np.float32)
        path = self.tmp_dir / "surround.wav"
        write_audio(path, audio, sample_rate)

        with self.assertRaisesRegex(ValueError, "supports mono/stereo"):
            AudioRestorer(str(path), str(self.tmp_dir / "out.wav"))

    def test_mixer_includes_guitar_and_piano_stems(self):
        sample_rate = 8000
        samples = np.full((sample_rate, 2), 0.01, dtype=np.float32)
        paths = {}
        volumes = {}
        for name in ("vocals", "drums", "bass", "other", "guitar", "piano"):
            path = self.tmp_dir / f"{name}.wav"
            write_audio(path, samples, sample_rate)
            paths[name] = str(path)
            volumes[name] = 1.0

        mixed, out_sr, headroom_db = mix_stems(paths, volumes)

        self.assertEqual(out_sr, sample_rate)
        self.assertEqual(mixed.shape, samples.shape)
        self.assertAlmostEqual(float(np.mean(mixed)), 0.06, delta=0.002)
        # Positive value = how much headroom was available (nothing was cut).
        self.assertGreater(headroom_db, 0.0)


if __name__ == "__main__":
    unittest.main()
