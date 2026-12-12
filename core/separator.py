import os
import time as _time

import numpy as np
import librosa
from shared.audio_io import load_audio, write_audio

class AIStemSeparator:
    """Разделение через Python API demucs. Не требует FFmpeg."""

    def __init__(self, input_path, output_folder):
        self.input_path = input_path
        self.output_folder = output_folder

    def separate(self, model_name="htdemucs", log_cb=None):
        def log(msg):
            if log_cb:
                log_cb(msg)

        log("Импорт torch и demucs…")
        try:
            import torch
            from demucs.pretrained import get_model
            from demucs.apply import apply_model
        except ImportError as e:
            raise Exception(f"pip install demucs torch torchaudio\n{e}")

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        log(f"  torch {torch.__version__}, устройство: {device.upper()}")
        if device == 'cpu':
            log("  ⚠ GPU не найден — будет медленно (5-15 мин)")

        log(f"Загрузка модели «{model_name}»…")
        log("  (при первом запуске скачивает ~80 МБ)")
        model = get_model(name=model_name)
        model.to(device).eval()

        target_sr = model.samplerate
        audio_channels = model.audio_channels
        source_names = model.sources
        log(f"  ✓ Модель: {len(source_names)} стемов: {source_names}")
        log(f"  Частота: {target_sr} Hz, каналов: {audio_channels}")

        log(f"Загрузка аудио: {os.path.basename(self.input_path)}")
        audio, sr = load_audio(self.input_path, sr=None, mono=False)
        if audio.ndim == 1:
            audio = audio[np.newaxis, :]
        if audio.shape[0] > audio_channels:
            raise ValueError(
                f"Input has {audio.shape[0]} channels but {model_name} expects "
                f"{audio_channels}. Convert/downmix the source explicitly first."
            )
        while audio.shape[0] < audio_channels:
            audio = np.concatenate([audio, audio[:1]], axis=0)

        duration = audio.shape[1] / sr
        log(f"  ✓ {sr} Hz, {duration:.1f} сек, {audio.shape[0]} каналов")

        if sr != target_sr:
            log(f"  Ресемплинг {sr} → {target_sr} Hz…")
            audio = np.stack([librosa.resample(audio[ch], orig_sr=sr, target_sr=target_sr)
                              for ch in range(audio.shape[0])])
            log("  ✓ Ресемплинг завершён")

        wav = torch.from_numpy(audio).float().unsqueeze(0)
        log(f"  Тензор: {wav.shape}")

        ref = wav.mean(0)
        wm, ws = ref.mean(), ref.std()
        wav = (wav - wm) / (ws + 1e-8)

        # Demucs splits on a segment grid with ``overlap`` context; report the
        # real number of inference windows instead of duration // segment,
        # which disagreed with apply_model and confused users.
        segment = model.segment if hasattr(model, 'segment') and model.segment else None
        if segment:
            overlap = 0.25
            stride = max(1, int(round(segment * (1.0 - overlap))))
            n_chunks = max(1, int(np.ceil(wav.shape[-1] / stride)))
            log(f"  Обработка: ≈{n_chunks} окон инференса "
                f"(сегмент {segment} сэмплов, перекрытие {overlap:.0%})")

        log("═" * 50)
        log("🔄 РАЗДЕЛЕНИЕ НАЧАТО…")
        log("   Это самый долгий этап ☕")
        log("═" * 50)

        t0 = _time.time()
        with torch.no_grad():
            sources = apply_model(model, wav.to(device), device=device,
                                  split=True, overlap=0.25, progress=True)

        elapsed = _time.time() - t0
        log(f"  ✓ Разделение: {elapsed:.0f} сек ({elapsed / 60:.1f} мин)")

        sources = sources * (ws + 1e-8) + wm
        if sources.dim() == 4:
            sources = sources[0]

        original_name = os.path.splitext(os.path.basename(self.input_path))[0]
        output_dir = os.path.join(self.output_folder, model_name, original_name)
        os.makedirs(output_dir, exist_ok=True)

        log(f"Сохранение {len(source_names)} стемов…")
        for i, name in enumerate(source_names):
            stem = sources[i].cpu().numpy().T
            mx = np.max(np.abs(stem))
            if mx > 1.0:
                stem = stem / mx * 0.95
            out_path = os.path.join(output_dir, f"{name}.wav")
            write_audio(out_path, stem.astype(np.float32), target_sr, subtype="PCM_16")
            log(f"  ✓ {name}.wav  ({stem.shape[0] / target_sr:.1f} сек)")

        log("═" * 50)
        log(f"✅ ГОТОВО!  Папка: {output_dir}")
        log(f"   Стемы: {', '.join(source_names)}")
        log("═" * 50)

        return output_dir


# ─────────────────────────────────────────────
