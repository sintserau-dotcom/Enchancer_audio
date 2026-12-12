"""Safety and protocol-level tests for the optional MCP interface."""

import asyncio
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import soundfile as sf

from core.mcp_tools import AudioMCPTools


class AudioMCPToolsTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.input_path = self.root / "reference.wav"
        samples = np.sin(
            np.arange(48000, dtype=np.float32) * (2 * np.pi * 440 / 48000)
        ) * 0.2
        sf.write(self.input_path, samples, 48000, subtype="PCM_24")
        self.tools = AudioMCPTools(self.root)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_requires_explicit_audio_root(self):
        with mock.patch.dict("os.environ", {"ENCHANCER_AUDIO_ROOT": ""}):
            with self.assertRaisesRegex(ValueError, "Set ENCHANCER_AUDIO_ROOT"):
                AudioMCPTools()

    def test_inspect_audio_returns_metadata_without_samples(self):
        result = self.tools.inspect_audio("reference.wav")
        self.assertEqual(result["channels"], 1)
        self.assertEqual(result["sample_rate_hz"], 48000)
        self.assertAlmostEqual(result["duration_seconds"], 1.0, places=3)
        self.assertNotIn("samples", result)
        json.dumps(result, allow_nan=False)

    def test_rejects_paths_outside_allowed_root(self):
        with tempfile.TemporaryDirectory() as outside:
            path = Path(outside) / "outside.wav"
            sf.write(path, np.zeros(100, dtype=np.float32), 48000)
            with self.assertRaises(PermissionError):
                self.tools.inspect_audio(str(path))

    def test_rejects_symlink_escape(self):
        with tempfile.TemporaryDirectory() as outside_dir:
            outside = Path(outside_dir) / "outside.wav"
            sf.write(outside, np.zeros(100, dtype=np.float32), 48000)
            link = self.root / "linked.wav"
            try:
                link.symlink_to(outside)
            except (OSError, NotImplementedError):
                self.skipTest("Symlinks are unavailable")
            with self.assertRaises(PermissionError):
                self.tools.inspect_audio("linked.wav")

    def test_rejects_oversized_files(self):
        small_limit = AudioMCPTools(self.root, max_file_mb=0.0001)
        with self.assertRaisesRegex(ValueError, "exceeds"):
            small_limit.inspect_audio("reference.wav")

    def test_rejects_unsupported_extensions(self):
        (self.root / "notes.txt").write_text("not audio", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Unsupported audio extension"):
            self.tools.inspect_audio("notes.txt")

    def test_analysis_returns_json_safe_measurements(self):
        result = self.tools.analyze_track("reference.wav")
        self.assertEqual(result["path"], str(self.input_path.resolve()))
        json.dumps(result, allow_nan=False)
        self.assertIn("lufs_integrated", result)
        self.assertIn("recommendations", result)

    def test_analysis_rejects_decoded_audio_over_limit_before_loading(self):
        constrained_tools = AudioMCPTools(self.root, max_decoded_mb=0.001)
        with mock.patch("core.mcp_tools.TrackAnalyzer") as analyzer:
            with self.assertRaisesRegex(ValueError, "Decoded audio exceeds"):
                constrained_tools.analyze_track("reference.wav")
        analyzer.assert_not_called()

    def test_enhance_audio_cleans_then_masters_without_overwriting_source(self):
        sample_rate = 48000
        rng = np.random.default_rng(31)
        time = np.arange(sample_rate * 2, dtype=np.float32) / sample_rate
        clean_tone = (
            0.06 * np.sin(2 * np.pi * 220 * time)
            + 0.025 * np.sin(2 * np.pi * 660 * time)
        )
        noisy = (clean_tone + rng.normal(0, 0.002, time.size)).astype(np.float32)
        sf.write(self.input_path, noisy, sample_rate, subtype="PCM_24")
        input_before = self.input_path.read_bytes()

        result = self.tools.enhance_audio(
            "reference.wav", noise_reduction_amount=0.1
        )

        output = Path(result["output_path"])
        self.assertTrue(output.is_file())
        self.assertEqual(output.name, "reference_enhanced.wav")
        self.assertEqual(sf.info(output).subtype, "PCM_24")
        self.assertEqual(self.input_path.read_bytes(), input_before)
        self.assertTrue(result["restoration"]["noise_reduction_requested"])
        self.assertFalse(result["restoration"]["pitch_or_timing_changed"])
        # У сигнала без пауз профиль шума не строится, и это должно быть
        # явно сообщено, а не замаскировано «успешной» обработкой.
        self.assertFalse(result["restoration"]["noise_reduction_applied"])
        self.assertIsNotNone(result["restoration"]["noise_reduction_skipped_reason"])
        self.assertTrue(any("Noise reduction was NOT applied" in w
                            for w in result["warnings"]))
        self.assertIn("input_lufs", result["mastering"])
        self.assertIsNotNone(result["analysis_before"]["integrated_lufs"])
        self.assertIsNotNone(result["analysis_after"]["integrated_lufs"])
        self.assertTrue(result["warnings"])
        json.dumps(result, allow_nan=False)

    def test_enhance_audio_rejects_aggressive_noise_reduction_setting(self):
        with self.assertRaisesRegex(ValueError, "between 0 and 0.5"):
            self.tools.enhance_audio("reference.wav", noise_reduction_amount=0.75)
        self.assertFalse((self.root / "reference_enhanced.wav").exists())

    def test_enhance_audio_cleans_up_reservation_after_restore_failure(self):
        output = self.root / "restore_failed.wav"
        with mock.patch(
            "core.restorer.AudioRestorer.process",
            side_effect=RuntimeError("restore failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "restore failed"):
                self.tools.enhance_audio(
                    "reference.wav", str(output), noise_reduction=False
                )
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.glob(".mcp-enhance-*")), [])

    def test_auto_master_creates_new_wav_and_preserves_input(self):
        input_before = self.input_path.read_bytes()
        result = self.tools.auto_master("reference.wav")
        output = Path(result["output_path"])
        self.assertTrue(output.is_file())
        self.assertEqual(output.suffix, ".wav")
        self.assertEqual(self.input_path.read_bytes(), input_before)
        info = sf.info(output)
        self.assertEqual(info.subtype, "PCM_24")
        json.dumps(result, allow_nan=False)

    def test_auto_master_refuses_existing_destination_and_input_overwrite(self):
        output = self.root / "already.wav"
        output.write_bytes(b"preserve this")
        with self.assertRaises(FileExistsError):
            self.tools.auto_master("reference.wav", str(output))
        self.assertEqual(output.read_bytes(), b"preserve this")

        with self.assertRaises(FileExistsError):
            self.tools.auto_master("reference.wav", str(self.input_path))
        self.assertTrue(sf.info(self.input_path).frames > 0)

    def test_auto_master_rejects_destination_outside_root(self):
        with tempfile.TemporaryDirectory() as outside:
            with self.assertRaises(PermissionError):
                self.tools.auto_master(
                    "reference.wav", str(Path(outside) / "master.wav")
                )

    def test_auto_master_uses_unique_default_name(self):
        first = self.root / "reference_mastered.wav"
        sf.write(first, np.zeros(100, dtype=np.float32), 48000, subtype="PCM_24")
        output = Path(self.tools.auto_master("reference.wav")["output_path"])
        self.assertEqual(output.name, "reference_mastered_2.wav")

    def test_auto_master_removes_reserved_output_if_processing_fails(self):
        output = self.root / "failed.wav"
        input_before = self.input_path.read_bytes()
        with mock.patch(
            "core.mcp_tools.run_auto_master", side_effect=RuntimeError("failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "failed"):
                self.tools.auto_master("reference.wav", str(output))
        self.assertFalse(output.exists())
        self.assertEqual(self.input_path.read_bytes(), input_before)

    def test_rejects_invalid_mastering_targets_before_audio_decode(self):
        with mock.patch("core.mcp_tools.get_audio_info") as get_info:
            with self.assertRaisesRegex(ValueError, "Target loudness"):
                self.tools.auto_master("reference.wav", target_lufs=-5)
        get_info.assert_not_called()


try:
    MCP_SDK_MAJOR = int(version("mcp").split(".", maxsplit=1)[0])
except (PackageNotFoundError, ValueError):
    MCP_SDK_MAJOR = 0


@unittest.skipUnless(
    MCP_SDK_MAJOR == 1,
    "Compatible MCP SDK 1.x is not installed",
)
class MCPServerTests(unittest.TestCase):
    def test_server_registers_expected_tools(self):
        from mcp_server import server

        tools = asyncio.run(server.list_tools())
        self.assertEqual(
            {tool.name for tool in tools},
            {"inspect_audio", "analyze_track", "auto_master", "enhance_audio"},
        )


if __name__ == "__main__":
    unittest.main()
