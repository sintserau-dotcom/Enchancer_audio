import contextlib
import os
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


def _normalize_channels(audio):
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        if arr.shape[0] <= arr.shape[1]:
            return arr
        return arr.T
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


def _load_with_soundfile(path):
    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    audio = _normalize_channels(audio)
    return audio, int(sr)


def _load_wav_native(path):
    with contextlib.closing(wave.open(str(path), "rb")) as wav:
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        sr = wav.getframerate()
        frames = wav.getnframes()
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
    return _normalize_channels(audio), int(sr)


def load_audio(path, sr=None, mono=False, duration=None):
    path = Path(path)
    errors = []
    loaders = []
    if path.suffix.lower() == ".wav":
        loaders.append(_load_wav_native)
    loaders.extend([_load_with_soundfile, lambda p: librosa.load(str(p), sr=None, mono=False)])

    audio = None
    sample_rate = None
    for loader in loaders:
        try:
            result = loader(path)
            if loader.__name__ == "<lambda>":
                audio, sample_rate = result
                audio = _normalize_channels(audio)
                sample_rate = int(sample_rate)
            else:
                audio, sample_rate = result
            break
        except Exception as exc:
            errors.append(f"{getattr(loader, '__name__', 'loader')}: {exc}")
    if audio is None:
        raise RuntimeError(f"Failed to load audio '{path}': {' | '.join(errors)}")

    if duration is not None and duration > 0:
        max_samples = int(sample_rate * duration)
        if audio.ndim == 1:
            audio = audio[:max_samples]
        else:
            audio = audio[:, :max_samples]

    audio, sample_rate = _resample_audio(audio, sample_rate, sr)
    if mono:
        audio = _to_mono(audio)
    return audio.astype(np.float32), int(sample_rate)


def write_audio(path, audio, sr, subtype="PCM_16", format=None):
    path = Path(path)
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[0] <= 8 and arr.shape[0] < arr.shape[1]:
        arr = arr.T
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
    except Exception:
        if path.suffix.lower() != ".wav":
            raise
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


def get_audio_duration(path):
    return get_audio_info(path).duration

