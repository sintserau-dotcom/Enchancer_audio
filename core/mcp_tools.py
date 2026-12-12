"""Safe, local tool functions shared by the MCP server and tests."""

from dataclasses import asdict
import math
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

from core.analyzer import TrackAnalyzer
from core.auto_master import auto_master as run_auto_master
from shared.audio_io import get_audio_info


SUPPORTED_AUDIO_SUFFIXES = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
_DEFAULT_MAX_FILE_MB = 512
_DEFAULT_MAX_DECODED_MB = 256


def _json_safe(value: Any) -> Any:
    """Convert analysis values to strict JSON-compatible Python values."""
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _positive_megabytes(value: Any, setting_name: str) -> float:
    try:
        megabytes = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{setting_name} must be a positive number") from exc
    if not math.isfinite(megabytes) or megabytes <= 0:
        raise ValueError(f"{setting_name} must be a positive number")
    return megabytes


def _same_file_identity(left, right) -> bool:
    """Compare the device/inode pair captured when a destination was reserved."""
    return left.st_dev == right.st_dev and left.st_ino == right.st_ino


class AudioMCPTools:
    """Expose existing audio functions inside a restricted local directory.

    Paths are resolved before use so traversal and symlink escapes outside the
    configured root are rejected. Mastering reserves its destination with an
    exclusive create and removes that reservation if processing fails.
    """

    def __init__(self, allowed_root=None, max_file_mb=None, max_decoded_mb=None):
        configured_root = (
            allowed_root
            if allowed_root is not None
            else os.environ.get("ENCHANCER_AUDIO_ROOT")
        )
        if not configured_root:
            raise ValueError(
                "Set ENCHANCER_AUDIO_ROOT to an existing folder the server may access"
            )
        self.allowed_root = Path(configured_root).expanduser().resolve()
        if not self.allowed_root.is_dir():
            raise ValueError(f"Audio root is not an existing directory: {self.allowed_root}")

        if max_file_mb is None:
            max_file_mb = os.environ.get("ENCHANCER_AUDIO_MAX_MB", _DEFAULT_MAX_FILE_MB)
        self.max_file_mb = _positive_megabytes(
            max_file_mb, "ENCHANCER_AUDIO_MAX_MB"
        )
        self.max_file_bytes = int(self.max_file_mb * 1024 * 1024)

        if max_decoded_mb is None:
            max_decoded_mb = os.environ.get(
                "ENCHANCER_AUDIO_MAX_DECODED_MB", _DEFAULT_MAX_DECODED_MB
            )
        self.max_decoded_mb = _positive_megabytes(
            max_decoded_mb, "ENCHANCER_AUDIO_MAX_DECODED_MB"
        )
        self.max_decoded_bytes = int(self.max_decoded_mb * 1024 * 1024)

    def _inside_root(self, path: Path) -> bool:
        try:
            path.relative_to(self.allowed_root)
            return True
        except ValueError:
            return False

    def _resolve_input(self, audio_path) -> tuple[Path, int]:
        if not isinstance(audio_path, str) or not audio_path.strip():
            raise ValueError("audio_path must be a non-empty path")
        candidate = Path(audio_path).expanduser()
        if not candidate.is_absolute():
            candidate = self.allowed_root / candidate
        resolved = candidate.resolve()
        if not self._inside_root(resolved):
            raise PermissionError("Audio path is outside ENCHANCER_AUDIO_ROOT")
        if not resolved.is_file():
            raise FileNotFoundError(f"Audio file does not exist: {resolved}")
        if resolved.suffix.lower() not in SUPPORTED_AUDIO_SUFFIXES:
            raise ValueError(
                "Unsupported audio extension. Use WAV, FLAC, MP3, OGG, or M4A"
            )
        size_bytes = resolved.stat().st_size
        if size_bytes == 0:
            raise ValueError("Audio file is empty")
        if size_bytes > self.max_file_bytes:
            raise ValueError(
                f"Audio file exceeds the configured limit of {self.max_file_mb:g} MiB"
            )
        return resolved, size_bytes

    def _audio_info(self, source: Path):
        info = get_audio_info(source)
        decoded_bytes = int(info.frames) * int(info.channels) * 4
        if decoded_bytes > self.max_decoded_bytes:
            raise ValueError(
                "Decoded audio exceeds the configured limit of "
                f"{self.max_decoded_mb:g} MiB; set ENCHANCER_AUDIO_MAX_DECODED_MB "
                "to raise it"
            )
        return info

    def _prepare_output(self, output_path) -> Path:
        if not isinstance(output_path, str) or not output_path.strip():
            raise ValueError("output_path must be a non-empty path")
        candidate = Path(output_path).expanduser()
        if not candidate.is_absolute():
            candidate = self.allowed_root / candidate
        if candidate.is_symlink():
            raise FileExistsError("Refusing to write through an output symlink")

        resolved = candidate.resolve()
        if not self._inside_root(resolved):
            raise PermissionError("Output path is outside ENCHANCER_AUDIO_ROOT")
        if resolved.suffix.lower() != ".wav":
            raise ValueError("Automatic mastering output must use the .wav extension")

        parent = resolved.parent
        parent.mkdir(parents=True, exist_ok=True)
        parent = parent.resolve()
        if not self._inside_root(parent):
            raise PermissionError("Output directory is outside ENCHANCER_AUDIO_ROOT")
        resolved = parent / resolved.name
        if resolved.exists() or resolved.is_symlink():
            raise FileExistsError(
                f"Output already exists; choose a new path to avoid overwriting: {resolved}"
            )
        return resolved

    def _default_output_candidates(self, source: Path, output_suffix: str):
        for index in range(1, 10000):
            duplicate_suffix = "" if index == 1 else f"_{index}"
            candidate = source.with_name(
                f"{source.stem}_{output_suffix}{duplicate_suffix}.wav"
            )
            try:
                yield self._prepare_output(str(candidate))
            except FileExistsError:
                # An existing output (including a symlink) is never replaced.
                continue

    def _reserve_new_output(self, source: Path, output_path, default_suffix: str):
        use_default_output = output_path is None or (
            isinstance(output_path, str) and not output_path.strip()
        )
        if use_default_output:
            for output in self._default_output_candidates(source, default_suffix):
                reservation = self._reserve_destination(output)
                if reservation is not None:
                    return output, reservation
            raise RuntimeError("Could not reserve a unique output filename")

        output = self._prepare_output(output_path)
        reservation = self._reserve_destination(output)
        if reservation is None:
            raise FileExistsError(
                f"Output already exists; choose a new path to avoid overwriting: {output}"
            )
        return output, reservation

    @staticmethod
    def _reserve_destination(output: Path):
        """Atomically claim a new filename so an existing file cannot be replaced."""
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        try:
            fd = os.open(str(output), flags, 0o600)
        except FileExistsError:
            return None
        try:
            return os.fstat(fd)
        finally:
            os.close(fd)

    @staticmethod
    def _remove_reservation_if_unchanged(output: Path, reservation) -> None:
        try:
            current = output.stat(follow_symlinks=False)
        except OSError:
            return
        if _same_file_identity(current, reservation):
            try:
                output.unlink()
            except OSError:
                pass

    @staticmethod
    def _validate_mastering_targets(target_lufs, true_peak_ceiling_dbtp):
        try:
            target_lufs = float(target_lufs)
        except (TypeError, ValueError) as exc:
            raise ValueError("Target loudness must be a number between -36 and -6 LUFS") from exc
        try:
            true_peak_ceiling_dbtp = float(true_peak_ceiling_dbtp)
        except (TypeError, ValueError) as exc:
            raise ValueError("True-peak ceiling must be a number between -6 and -0.1 dBTP") from exc

        if not math.isfinite(target_lufs) or not -36.0 <= target_lufs <= -6.0:
            raise ValueError("Target loudness must be between -36 and -6 LUFS")
        if (
            not math.isfinite(true_peak_ceiling_dbtp)
            or not -6.0 <= true_peak_ceiling_dbtp <= -0.1
        ):
            raise ValueError("True-peak ceiling must be between -6 and -0.1 dBTP")
        return target_lufs, true_peak_ceiling_dbtp

    @staticmethod
    def _validate_noise_reduction_amount(amount) -> float:
        try:
            amount = float(amount)
        except (TypeError, ValueError) as exc:
            raise ValueError("noise_reduction_amount must be between 0 and 0.5") from exc
        if not math.isfinite(amount) or not 0.0 <= amount <= 0.5:
            raise ValueError("noise_reduction_amount must be between 0 and 0.5")
        return amount

    @staticmethod
    def _validate_boolean(value, option_name: str) -> bool:
        if not isinstance(value, bool):
            raise ValueError(f"{option_name} must be true or false")
        return value

    @staticmethod
    def _analysis_summary(result: dict[str, Any]) -> dict[str, Any]:
        issues = []
        for issue in result.get("issues", []):
            if isinstance(issue, (list, tuple)) and len(issue) == 3:
                severity, title, details = issue
                issues.append(
                    {"severity": severity, "title": title, "details": details}
                )
        summary = {
            "integrated_lufs": result.get("lufs_integrated"),
            "loudness_range_lu": result.get("loudness_range_lu"),
            "sample_peak_dbfs": result.get("peak_db"),
            "rms_dbfs": result.get("rms_db"),
            "character": result.get("character"),
            # Primary tonal diagnosis: band levels in dB relative to 500 Hz - 2 kHz.
            # Percentage-of-energy splits are reported for reference only because
            # they barely separate dense programme material.
            "spectral_balance_db_reference": result.get("balance"),
            "spectral_energy_percent": {
                "low": result.get("pct_low"),
                "mid": result.get("pct_mid"),
                "high": result.get("pct_high"),
            },
            "issues": issues,
        }
        return _json_safe(summary)

    @staticmethod
    def _safe_eq_gain(suggested_settings, key: str) -> float:
        try:
            gain = float(suggested_settings.get(key, 0.0))
        except (TypeError, ValueError):
            return 0.0
        if not math.isfinite(gain):
            return 0.0
        return round(max(-2.0, min(2.0, gain)), 2)

    def _render_reserved_output(
        self,
        source: Path,
        output: Path,
        reservation,
        target_lufs: float,
        true_peak_ceiling_dbtp: float,
        reported_input_path: Path | None = None,
    ) -> dict[str, Any]:
        try:
            result = run_auto_master(
                source,
                output,
                target_lufs=target_lufs,
                true_peak_ceiling_dbtp=true_peak_ceiling_dbtp,
            )
            if output.is_symlink() or not output.is_file() or output.stat().st_size == 0:
                raise RuntimeError("Automatic mastering did not produce a valid output file")
            if not self._inside_root(output.resolve()):
                raise PermissionError("Output path is outside ENCHANCER_AUDIO_ROOT")
        except BaseException:
            self._remove_reservation_if_unchanged(output, reservation)
            raise

        payload = asdict(result)
        payload.update(
            {
                "input_path": str(reported_input_path or source),
                "output_path": str(output),
            }
        )
        return _json_safe(payload)

    def inspect_audio(self, audio_path: str) -> dict[str, Any]:
        """Return file/container metadata without sending audio to the agent."""
        source, size_bytes = self._resolve_input(audio_path)
        info = get_audio_info(source)
        return _json_safe(
            {
                "path": str(source),
                "format": info.format,
                "subtype": info.subtype,
                "channels": info.channels,
                "sample_rate_hz": info.samplerate,
                "duration_seconds": info.duration,
                "frames": info.frames,
                "file_size_bytes": size_bytes,
                "file_size_mib": round(size_bytes / (1024 * 1024), 3),
            }
        )

    def analyze_track(self, audio_path: str) -> dict[str, Any]:
        """Run the existing analyzer and return strict JSON-compatible measurements."""
        source, _ = self._resolve_input(audio_path)
        self._audio_info(source)
        result = TrackAnalyzer(str(source)).analyze()
        result["path"] = str(source)
        return _json_safe(result)

    def auto_master(
        self,
        audio_path: str,
        output_path: str | None = None,
        target_lufs: float = -14.0,
        true_peak_ceiling_dbtp: float = -1.0,
    ) -> dict[str, Any]:
        """Create a new PCM-24 WAV and return its measurements and path.

        Existing destinations are never overwritten. When ``output_path`` is
        omitted, a unique ``*_mastered.wav`` path is chosen next to the input.
        """
        target_lufs, true_peak_ceiling_dbtp = self._validate_mastering_targets(
            target_lufs, true_peak_ceiling_dbtp
        )
        source, _ = self._resolve_input(audio_path)
        info = self._audio_info(source)
        if info.channels not in (1, 2):
            raise ValueError(
                "Automatic music mastering supports mono/stereo only; "
                f"got {info.channels} channels"
            )

        output, reservation = self._reserve_new_output(
            source, output_path, default_suffix="mastered"
        )
        return self._render_reserved_output(
            source,
            output,
            reservation,
            target_lufs,
            true_peak_ceiling_dbtp,
        )

    def enhance_audio(
        self,
        audio_path: str,
        output_path: str | None = None,
        target_lufs: float = -14.0,
        true_peak_ceiling_dbtp: float = -1.0,
        noise_reduction: bool = True,
        noise_reduction_amount: float = 0.2,
        tone_correction: bool = True,
        de_ess: bool = False,
    ) -> dict[str, Any]:
        """Run conservative cleanup, analysis-guided EQ, then safe mastering.

        This uses the application's DSP restoration chain, not a dedicated
        generative-artifact repair model. It never alters pitch or timing and
        does not add analog noise or other effects.
        """
        target_lufs, true_peak_ceiling_dbtp = self._validate_mastering_targets(
            target_lufs, true_peak_ceiling_dbtp
        )
        noise_reduction = self._validate_boolean(noise_reduction, "noise_reduction")
        tone_correction = self._validate_boolean(tone_correction, "tone_correction")
        de_ess = self._validate_boolean(de_ess, "de_ess")
        noise_reduction_amount = self._validate_noise_reduction_amount(
            noise_reduction_amount
        )

        source, _ = self._resolve_input(audio_path)
        info = self._audio_info(source)
        if info.channels not in (1, 2):
            raise ValueError(
                "Automatic enhancement supports mono/stereo only; "
                f"got {info.channels} channels"
            )
        if de_ess and info.samplerate <= 14000:
            raise ValueError("de_ess requires a sample rate above 14 kHz")

        try:
            from core.restorer import AudioRestorer
        except ImportError as exc:
            raise RuntimeError(
                "Audio restoration dependencies are missing. Install "
                "requirements-mcp.txt in this Python environment."
            ) from exc

        output, reservation = self._reserve_new_output(
            source, output_path, default_suffix="enhanced"
        )
        try:
            before = TrackAnalyzer(str(source)).analyze()
            input_lufs = before.get("lufs_integrated", float("nan"))
            if not math.isfinite(float(input_lufs)):
                raise ValueError(
                    "Cannot enhance a silent or too-short file; integrated loudness "
                    "needs at least 0.4 seconds of non-silent mono/stereo audio"
                )

            suggested = before.get("suggested_settings", {})
            eq_gains = {
                "eq_bass_gain": self._safe_eq_gain(suggested, "eq_bass"),
                "eq_mid_gain": self._safe_eq_gain(suggested, "eq_mid"),
                "eq_high_gain": self._safe_eq_gain(suggested, "eq_high"),
            }
            if not tone_correction:
                eq_gains = {key: 0.0 for key in eq_gains}

            settings = {
                "noise_reduction": noise_reduction,
                "noise_prop": noise_reduction_amount,
                "gate_enabled": False,
                "deesser": de_ess,
                **eq_gains,
                "compressor_threshold": 0.0,
                "output_gain_db": 0.0,
                "reverb_wet": 0.0,
                "limiter_threshold": 0.0,
            }

            with tempfile.TemporaryDirectory(
                prefix=".mcp-enhance-", dir=str(self.allowed_root)
            ) as staging_dir:
                intermediate = Path(staging_dir) / "restored.wav"
                restorer = AudioRestorer(str(source), str(intermediate))
                restorer.process(settings, output_subtype="PCM_24")
                noise_report = restorer.noise_report or {}
                if not intermediate.is_file() or intermediate.stat().st_size == 0:
                    raise RuntimeError("Audio cleanup did not create a valid intermediate WAV")
                mastering = self._render_reserved_output(
                    intermediate,
                    output,
                    reservation,
                    target_lufs,
                    true_peak_ceiling_dbtp,
                    reported_input_path=source,
                )
        except BaseException:
            self._remove_reservation_if_unchanged(output, reservation)
            raise

        warnings = [
            (
                "This is conservative DSP cleanup, not a dedicated AI-generation "
                "artifact repair model."
            ),
        ]
        if noise_reduction and not noise_report.get("applied"):
            warnings.append(
                "Noise reduction was NOT applied because no quiet passage suitable "
                "for a noise profile was found: "
                f"{noise_report.get('reason') or 'unknown reason'}. "
                "The audio was left undenoised instead of being degraded by an "
                "unguided filter."
            )
        warnings += [
            (
                "It can reduce noise and correct broad tonal imbalance, but cannot "
                "reliably repair every metallic, warbling, or hallucinated sound. "
                "Check the result by listening."
            ),
        ]
        try:
            after = TrackAnalyzer(str(output)).analyze()
            analysis_after = self._analysis_summary(after)
        except Exception as exc:
            analysis_after = None
            warnings.append(f"Post-processing analysis could not be completed: {exc}")

        mastering_metrics = {
            key: value
            for key, value in mastering.items()
            if key not in {"input_path", "output_path"}
        }
        return _json_safe(
            {
                "input_path": str(source),
                "output_path": str(output),
                "processing_order": [
                    "source analysis",
                    "conservative restoration",
                    "analysis-guided EQ",
                    "LUFS and true-peak mastering",
                ],
                "restoration": {
                    "noise_reduction_requested": noise_reduction,
                    "noise_reduction_applied": bool(noise_report.get("applied")),
                    "noise_reduction_skipped_reason": (
                        noise_report.get("reason") or None
                    ),
                    "noise_profile_dynamic_range_db": noise_report.get(
                        "dynamic_range_db"
                    ),
                    "noise_profile_coverage": noise_report.get("coverage"),
                    "noise_reduction_amount": (
                        noise_reduction_amount if noise_report.get("applied") else 0.0
                    ),
                    "tone_correction_enabled": tone_correction,
                    "eq_gain_db": eq_gains,
                    "de_esser_enabled": de_ess,
                    "gate_enabled": False,
                    "compression_enabled": False,
                    "reverb_enabled": False,
                    "pitch_or_timing_changed": False,
                },
                "analysis_before": self._analysis_summary(before),
                "analysis_after": analysis_after,
                "mastering": mastering_metrics,
                "warnings": warnings,
            }
        )
