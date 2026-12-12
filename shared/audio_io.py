import contextlib
import wave
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


@dataclass
class AudioFileInfo:
    format: str
    subtype: str
    channels: int
    samplerate: int
    duration: float
    frames: int


def _probe_sample_rate(path):
    """Return the container sample rate without decoding audio, if cheap."""
    try:
        return int(sf.info(str(path)).samplerate)
    except Exception:
        return None


def _normalize_channels(audio, *, channels_first):
    """Return mono as 1-D and multichannel audio as channels-first 2-D."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        return arr if channels_first else arr.T
    raise ValueError(f"Unsupported audio shape: {arr.shape}")


def _resample_audio(audio, orig_sr, target_sr):
    if target_sr is None or orig_sr == target_sr:
        return audio, orig_sr
    if audio.ndim == 1:
        return librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr).astype(np.float32), target_sr
    channels = [
        librosa.resample(audio[ch], orig_sr=orig_sr, target_sr=target_sr).astype(np.float32)
        for ch in range(audio.shape[0])
    ]
    return np.stack(channels, axis=0), target_sr


def _to_mono(audio):
    if audio.ndim == 1:
        return audio
    return np.mean(audio, axis=0, dtype=np.float32)


def _load_with_soundfile(path, max_frames=None):
    # SoundFile returns frames-first; normalize it to the internal channel-first convention.
    audio, sr = sf.read(
        path, dtype="float32", always_2d=False,
        frames=max_frames if max_frames is not None else -1,
    )
    return _normalize_channels(audio, channels_first=False), int(sr)


def _load_with_librosa(path, max_frames=None):
    # librosa returns channel-first audio when mono=False.
    if max_frames is None:
        audio, sr = librosa.load(str(path), sr=None, mono=False)
    else:
        # librosa's ``duration`` is expressed in seconds of the source file.
        with_sr = sf.info(str(path)).samplerate if path.suffix.lower() != ".wav" else None
        duration = None
        if with_sr:
            duration = max_frames / float(with_sr)
        audio, sr = librosa.load(
            str(path), sr=None, mono=False, duration=duration
        )
    return _normalize_channels(audio, channels_first=True), int(sr)


def _load_wav_native(path, max_frames=None):
    with contextlib.closing(wave.open(str(path), "rb")) as wav:
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        sr = wav.getframerate()
        frames = wav.getnframes()
        if max_frames is not None:
            frames = min(frames, int(max_frames))
        raw = wav.readframes(frames)
    dtype_map = {1: np.uint8, 2: np.int16, 3: np.uint8, 4: np.int32}
    if sample_width not in dtype_map:
        raise ValueError(f"Unsupported WAV sample width: {sample_width}")
    if sample_width == 3:
        data = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (
            data[:, 0].astype(np.int32)
            | (data[:, 1].astype(np.int32) << 8)
            | (data[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed).astype(np.int32)
        audio = signed.astype(np.float32) / float(1 << 23)
    else:
        data = np.frombuffer(raw, dtype=dtype_map[sample_width])
        if sample_width == 1:
            audio = (data.astype(np.float32) - 128.0) / 128.0
        else:
            audio = data.astype(np.float32) / float(1 << (sample_width * 8 - 1))
    if channels > 1:
        audio = audio.reshape(-1, channels).T
    return _normalize_channels(audio, channels_first=True), int(sr)


def load_audio(path, sr=None, mono=False, duration=None):
    """Load audio as float32, returning channels-first unless ``mono=True``.

    Mono files are returned as a 1-D array. Multichannel files are returned as
    ``(channels, samples)`` regardless of the backend's native layout.
    """
    path = Path(path)
    errors = []
    loaders = []
    if path.suffix.lower() == ".wav":
        loaders.append(_load_wav_native)
    loaders.extend([_load_with_soundfile, _load_with_librosa])

    # Only the requested prefix is decoded when a duration limit is given, so
    # previewing the first minute of a long file does not read it all.
    max_frames = None
    duration = float(duration) if duration is not None and duration > 0 else None

    audio = None
    sample_rate = None
    for loader in loaders:
        try:
            try:
                if duration is not None:
                    probe_rate = _probe_sample_rate(path)
                    max_frames = int(probe_rate * duration) if probe_rate else None
                audio, sample_rate = loader(path, max_frames=max_frames)
            except TypeError:
                # Fallback loaders that do not accept the limit read the whole
                # file; the post-load truncation below still applies.
                audio, sample_rate = loader(path)
            break
        except Exception as exc:
            errors.append(f"{getattr(loader, '__name__', 'loader')}: {exc}")
    if audio is None:
        raise RuntimeError(f"Failed to load audio '{path}': {' | '.join(errors)}")

    if duration is not None:
        max_samples = int(sample_rate * duration)
        if audio.ndim == 1:
            audio = audio[:max_samples]
        else:
            audio = audio[:, :max_samples]

    audio, sample_rate = _resample_audio(audio, sample_rate, sr)
    if mono:
        audio = _to_mono(audio)
    return audio.astype(np.float32), int(sample_rate)


_PCM_BITS = {"PCM_S8": 8, "PCM_16": 16, "PCM_24": 24, "PCM_32": 32}


def _tpdf_dither(arr, bits):
    """Add TPDF dither at the target quantisation step.

    Without it, truncating a 32-bit float result (or a 24-bit intermediate)
    into 16-bit PCM produces correlated quantisation distortion; with it the
    error is noise-shaped-free, uncorrelated and 4.8 dB quieter at equal peak.
    """
    step = 1.0 / float(2 ** (bits - 1))
    noise = (
        np.random.random(arr.shape) + np.random.random(arr.shape) - 1.0
    ).astype(np.float32)
    return arr + noise * step


def write_audio(path, audio, sr, subtype="PCM_16", format=None, *,
                channels_first=False, dither=False):
    """Write mono or samples-first audio; set ``channels_first`` explicitly if needed.

    ``dither=True`` applies TPDF dither before integer PCM quantisation. It is
    off by default so callers that already dither, or that export lossless
    float/int formats, are not modified.
    """
    path = Path(path)
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim not in (1, 2):
        raise ValueError(f"Audio must be 1-D or 2-D, got shape {arr.shape}")
    if channels_first and arr.ndim == 2:
        arr = arr.T
    if sr <= 0:
        raise ValueError("Sample rate must be positive")
    if dither and subtype in _PCM_BITS:
        arr = _tpdf_dither(arr, _PCM_BITS[subtype])
    try:
        sf.write(str(path), arr, sr, subtype=subtype, format=format)
        return
    except Exception as exc:
        if path.suffix.lower() != ".wav":
            raise RuntimeError(f"Failed to write audio '{path}': {exc}") from exc

    clipped = np.clip(arr, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    channels = 1 if pcm.ndim == 1 else pcm.shape[1]
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(int(sr))
        wav.writeframes(pcm.tobytes())


def get_audio_info(path):
    path = Path(path)
    try:
        info = sf.info(str(path))
        return AudioFileInfo(
            format=info.format,
            subtype=info.subtype,
            channels=info.channels,
            samplerate=info.samplerate,
            duration=info.duration,
            frames=info.frames,
        )
    except Exception as info_error:
        if path.suffix.lower() == ".wav":
            with contextlib.closing(wave.open(str(path), "rb")) as wav:
                frames = wav.getnframes()
                sr = wav.getframerate()
                return AudioFileInfo(
                    format="WAV",
                    subtype=f"PCM_{wav.getsampwidth() * 8}",
                    channels=wav.getnchannels(),
                    samplerate=sr,
                    duration=frames / sr if sr else 0.0,
                    frames=frames,
                )

        try:
            audio, sr = _load_with_librosa(path)
        except Exception as load_error:
            raise RuntimeError(
                f"Failed to inspect audio '{path}': {info_error} | {load_error}"
            ) from load_error
        frames = audio.shape[-1]
        channels = 1 if audio.ndim == 1 else audio.shape[0]
        return AudioFileInfo(
            format=path.suffix.lstrip(".").upper() or "UNKNOWN",
            subtype="UNKNOWN",
            channels=channels,
            samplerate=sr,
            duration=frames / sr if sr else 0.0,
            frames=frames,
        )


def get_audio_duration(path):
    return get_audio_info(path).duration

