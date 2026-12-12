"""Mix one or more Demucs stems while preserving their relative balance."""

import os

import numpy as np

from shared.audio_io import load_audio

STEM_NAMES = ("vocals", "drums", "bass", "other", "guitar", "piano")


def mix_stems(stem_paths, stem_volumes):
    """Return a samples-first stereo mix and sample rate.

    Mono stems are duplicated to stereo. Surround stems are rejected instead
    of silently truncating channels. Inputs are resampled to the first loaded
    stem's sample rate by ``load_audio`` and clipped only by a common gain if
    the resulting mix exceeds full scale.
    """
    result = None
    sample_rate = None

    for name in STEM_NAMES:
        path = stem_paths.get(name, "")
        volume = float(stem_volumes.get(name, 0.0))
        if not path or not os.path.exists(path) or volume == 0:
            continue

        audio, file_sr = load_audio(path, sr=sample_rate, mono=False)
        if sample_rate is None:
            sample_rate = file_sr
        if audio.ndim == 1:
            audio = audio[np.newaxis, :]
        if audio.shape[0] > 2:
            raise ValueError(
                f"Stem {name} has {audio.shape[0]} channels; mono/stereo is supported"
            )
        if audio.shape[0] == 1:
            audio = np.repeat(audio, 2, axis=0)

        audio = audio * volume
        if result is None:
            result = audio
        else:
            min_length = min(result.shape[1], audio.shape[1])
            result = result[:, :min_length] + audio[:, :min_length]

    if result is None:
        raise ValueError("No loaded stems with non-zero volume")

    peak = float(np.max(np.abs(result)))
    headroom_db = 20.0 * np.log10(0.95 / peak) if peak > 0 else 0.0
    if peak > 1.0:
        # A single shared gain preserves the balance the user set. Report how
        # much was taken off so the caller can tell the user why a quiet stem
        # got quieter, instead of silently rescaling the mix.
        result = result * (0.95 / peak)
    return result.T.astype(np.float32), sample_rate, float(headroom_db)
