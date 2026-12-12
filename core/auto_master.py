"""Transparent loudness normalization for a one-click music workflow."""

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile

import logging

import numpy as np
from scipy.signal import resample_poly

LOGGER = logging.getLogger(__name__)

from shared.audio_io import get_audio_info, load_audio, write_audio
from shared.loudness import measure_loudness


_TRUE_PEAK_SAFETY_MARGIN_DB = 0.1


@dataclass(frozen=True)
class AutoMasterResult:
    input_lufs: float
    output_lufs: float
    input_sample_peak_dbfs: float
    output_sample_peak_dbfs: float
    input_true_peak_dbtp: float
    output_true_peak_dbtp: float
    target_lufs: float
    true_peak_ceiling_dbtp: float
    true_peak_safety_margin_db: float
    requested_gain_db: float
    applied_gain_db: float
    target_reached: bool
    true_peak_limited: bool
    sample_rate: int
    channels: int
    duration: float


def _peak_db(signal):
    peak = float(np.max(np.abs(signal))) if signal.size else 0.0
    return float(20.0 * np.log10(max(peak, 1e-12)))


def _true_peak_db(signal, oversample=4, chunk_samples=262144):
    """Estimate dBTP by 4x oversampling with bounded temporary memory."""
    sample_count = signal.shape[1]
    if sample_count <= chunk_samples:
        return _peak_db(resample_poly(signal, up=oversample, down=1, axis=1))

    core_size = max(oversample, (chunk_samples // oversample) * oversample)
    # Keep filter context around each core. Align chunk starts to the
    # oversampling grid so all chunks use the same interpolation phase.
    overlap = 64 * oversample
    peak = 0.0
    for core_start in range(0, sample_count, core_size):
        core_end = min(core_start + core_size, sample_count)
        window_start = max(0, core_start - overlap)
        window_end = min(sample_count, core_end + overlap)
        block = resample_poly(
            signal[:, window_start:window_end], up=oversample, down=1, axis=1
        )
        keep_start = (core_start - window_start) * oversample
        keep_end = min((core_end - window_start) * oversample, block.shape[1])
        if keep_end > keep_start:
            peak = max(peak, float(np.max(np.abs(block[:, keep_start:keep_end]))))
    return float(20.0 * np.log10(max(peak, 1e-12)))


def auto_master(input_path, output_path, target_lufs=-14.0,
                true_peak_ceiling_dbtp=-1.0):
    """Normalize mono/stereo music toward an LUFS target with a true-peak ceiling.

    The processing is intentionally gain-only: no automatic EQ, compression,
    reverb, or spectral "correction" is applied. A small guard band is kept
    below the requested true-peak ceiling; if safety limits the gain, the output
    may remain quieter than the requested LUFS target. The source file is never
    overwritten.
    """
    input_file = Path(input_path)
    output_file = Path(output_path)
    try:
        same_file = input_file.samefile(output_file)
    except FileNotFoundError:
        same_file = input_file.resolve() == output_file.resolve()
    if same_file:
        raise ValueError("Choose a different output file; the source is never overwritten")
    if output_file.suffix.lower() != ".wav":
        raise ValueError("Automatic mastering exports a WAV file; choose a .wav output path")

    target_lufs = float(target_lufs)
    true_peak_ceiling_dbtp = float(true_peak_ceiling_dbtp)
    if not np.isfinite(target_lufs) or not -36.0 <= target_lufs <= -6.0:
        raise ValueError("Target loudness must be between -36 and -6 LUFS")
    if (not np.isfinite(true_peak_ceiling_dbtp)
            or not -6.0 <= true_peak_ceiling_dbtp <= -0.1):
        raise ValueError("True-peak ceiling must be between -6 and -0.1 dBTP")

    audio, sample_rate = load_audio(input_file, sr=None, mono=False)
    if audio.ndim == 1:
        audio = audio[np.newaxis, :]
    if audio.ndim != 2 or audio.shape[0] not in (1, 2):
        channels = audio.shape[0] if audio.ndim == 2 else "unknown"
        raise ValueError(
            f"Automatic music mastering supports mono/stereo only; got {channels} channels"
        )
    if audio.shape[1] < 2:
        raise ValueError("Audio is empty or too short to process")
    if not np.isfinite(audio).all():
        raise ValueError("Input contains NaN or infinite samples")

    samples_first = audio.T.astype(np.float32, copy=False)
    input_lufs, _ = measure_loudness(samples_first, sample_rate)
    if not np.isfinite(input_lufs):
        raise ValueError(
            "Integrated loudness is unavailable; use a non-silent mono/stereo clip "
            "at least 0.4 seconds long"
        )

    input_sample_peak_dbfs = _peak_db(audio)
    input_true_peak_dbtp = _true_peak_db(audio)
    requested_gain_db = target_lufs - input_lufs
    gain_allowed_by_true_peak = (
        true_peak_ceiling_dbtp - input_true_peak_dbtp - _TRUE_PEAK_SAFETY_MARGIN_DB
    )
    applied_gain_db = min(requested_gain_db, gain_allowed_by_true_peak)
    true_peak_limited = applied_gain_db < requested_gain_db - 1e-6

    gain = 10.0 ** (applied_gain_db / 20.0)
    processed = (samples_first * gain).astype(np.float32, copy=False)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    temp_fd, temp_name = tempfile.mkstemp(
        prefix=f".{output_file.stem}.", suffix=".wav", dir=output_file.parent
    )
    os.close(temp_fd)
    temp_file = Path(temp_name)
    try:
        write_audio(temp_file, processed, sample_rate, subtype="PCM_24")
        export_info = get_audio_info(temp_file)
        if export_info.subtype != "PCM_24":
            raise RuntimeError(
                f"Expected WAV PCM 24-bit export, got {export_info.subtype}"
            )
        if (export_info.samplerate != sample_rate
                or export_info.channels != audio.shape[0]):
            raise RuntimeError("Export verification found a changed sample rate or channel count")

        # Measure the written file so the report reflects its actual PCM output.
        written, written_sr = load_audio(temp_file, sr=None, mono=False)
        if written.ndim == 1:
            written = written[np.newaxis, :]
        output_lufs, _ = measure_loudness(written.T, written_sr)
        if not np.isfinite(output_lufs):
            raise RuntimeError("Could not verify output loudness after export")

        output_sample_peak_dbfs = _peak_db(written)
        output_true_peak_dbtp = _true_peak_db(written)
        if output_true_peak_dbtp > true_peak_ceiling_dbtp:
            raise RuntimeError(
                "Export verification found a true peak above the requested ceiling"
            )
        target_reached = abs(output_lufs - target_lufs) <= 0.25

        result = AutoMasterResult(
            input_lufs=input_lufs,
            output_lufs=output_lufs,
            input_sample_peak_dbfs=input_sample_peak_dbfs,
            output_sample_peak_dbfs=output_sample_peak_dbfs,
            input_true_peak_dbtp=input_true_peak_dbtp,
            output_true_peak_dbtp=output_true_peak_dbtp,
            target_lufs=target_lufs,
            true_peak_ceiling_dbtp=true_peak_ceiling_dbtp,
            true_peak_safety_margin_db=_TRUE_PEAK_SAFETY_MARGIN_DB,
            requested_gain_db=requested_gain_db,
            applied_gain_db=applied_gain_db,
            target_reached=target_reached,
            true_peak_limited=true_peak_limited,
            sample_rate=written_sr,
            channels=written.shape[0],
            duration=written.shape[1] / written_sr,
        )
        # Stage next to the destination, then replace it atomically. A failed
        # export therefore does not destroy a previous result.
        os.replace(temp_file, output_file)
        return result
    finally:
        # After a successful replace the temporary file no longer exists.
        # ``missing_ok`` covers that, but on Windows a delete of a file still
        # held open raises PermissionError instead of FileNotFoundError, so the
        # cleanup must not be allowed to turn a successful export into a
        # failure.
        try:
            temp_file.unlink(missing_ok=True)
        except OSError:
            LOGGER.debug("Could not remove temporary file %s", temp_file,
                         exc_info=True)
