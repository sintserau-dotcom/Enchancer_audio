import random

import librosa
import numpy as np
from scipy import signal
from shared.audio_io import load_audio

class AntiDetectProcessor:
    """Дополнительная постобработка аудио с мягкими параметрами.

    Эти эффекты меняют сигнал, но не гарантируют изменения результатов
    каких-либо систем распознавания происхождения аудио.
    """

    def __init__(self, path):
        self.audio, self.sr = load_audio(path, sr=None, mono=False)
        if self.audio.ndim == 1:
            self.audio = self.audio[np.newaxis, :]
        self.original_peak = np.max(np.abs(self.audio))

    def resample_chain(self, intermediate_sr=48000):
        """Round-trip through a high-quality soxr resampler without changing length."""
        if self.sr == intermediate_sr:
            intermediate_sr = 96000

        original_length = self.audio.shape[1]
        up = np.stack([librosa.resample(
            self.audio[ch], orig_sr=self.sr, target_sr=intermediate_sr,
            res_type='soxr_hq', fix=False,
        ) for ch in range(self.audio.shape[0])])
        resampled = np.stack([librosa.resample(
            up[ch], orig_sr=intermediate_sr, target_sr=self.sr,
            res_type='soxr_hq', fix=False,
        ) for ch in range(up.shape[0])])

        # Some sample-rate ratios round to a neighboring frame count. Keep the
        # source duration stable rather than silently adding/removing samples.
        if resampled.shape[1] < original_length:
            resampled = np.pad(
                resampled, ((0, 0), (0, original_length - resampled.shape[1]))
            )
        self.audio = resampled[:, :original_length].astype(np.float32, copy=False)
        return self

    def micro_pitch_shift(self, cents=3):
        """Микро-сдвиг высоты тона.
        v2: уменьшено до ±3 центов (было ±5), используем высокое качество."""
        semitones = cents / 100.0 * (1 if random.random() > 0.5 else -1)
        self.audio = np.stack([
            librosa.effects.pitch_shift(self.audio[ch], sr=self.sr,
                                        n_steps=semitones, n_fft=4096)
            for ch in range(self.audio.shape[0])])
        return self

    def micro_time_stretch(self, factor=0.999):
        """Микро-изменение темпа.
        v2: уменьшено до 0.1% (было 0.2%)."""
        channels = [librosa.effects.time_stretch(self.audio[ch], rate=factor)
                    for ch in range(self.audio.shape[0])]
        min_len = min(ch.shape[0] for ch in channels)
        self.audio = np.stack([ch[:min_len] for ch in channels])
        return self

    def add_analog_character(self, warmth=0.15, noise_level=-72):
        """Имитация аналогового тракта.
        v2: warmth снижен с 0.3 до 0.15, шум с -60 до -72 дБ.
        Еле заметное тепло вместо явного окрашивания."""
        for ch in range(self.audio.shape[0]):
            y = self.audio[ch].copy()

            # Очень мягкое насыщение
            if warmth > 0:
                drive = 1.0 + warmth * 0.3  # было 0.5
                y = np.tanh(y * drive) / np.tanh(drive)

            # Минимальная асимметрия
            if warmth > 0.1:
                y = y + warmth * 0.008 * y * y  # было 0.02

            # Очень тихий шум
            if noise_level > -80:
                noise_amp = 10 ** (noise_level / 20)
                white = np.random.randn(len(y)).astype(np.float32) * noise_amp
                b, a = signal.butter(1, 150 / (self.sr / 2), btype='low')
                pink = signal.filtfilt(b, a, white)
                y = y + pink

            self.audio[ch] = y
        return self

    def add_room_tone(self, level=-65):
        """Добавляет шум помещения.
        v2: уровень снижен с -55 до -65 дБ. Практически неслышим,
        но меняет статистику тишины."""
        amp = 10 ** (level / 20)
        for ch in range(self.audio.shape[0]):
            noise = np.random.randn(self.audio.shape[1]).astype(np.float32) * amp
            # Узкополосный фильтр (характерный для комнаты)
            b, a = signal.butter(2, [150 / (self.sr / 2), 3000 / (self.sr / 2)],
                                 btype='band')
            room = signal.filtfilt(b, a, noise)
            self.audio[ch] = self.audio[ch] + room
        return self

    def stereo_humanize(self, amount=0.001):
        """Apply a very small inter-channel delay and level variation to stereo."""
        if self.audio.shape[0] != 2:
            return self

        n = self.audio.shape[1]
        delay_samples = int(amount * self.sr)  # ~44 сэмпла при 44100

        if 0 < delay_samples < n:
            delayed = np.zeros_like(self.audio[1])
            delayed[delay_samples:] = self.audio[1][:-delay_samples]
            # 99% оригинал + 1% задержанный (было 97/3)
            self.audio[1] = 0.99 * self.audio[1] + 0.01 * delayed

        # ±0.15 дБ (было ±0.5)
        self.audio[0] *= 10 ** (random.uniform(-0.008, 0.008))
        self.audio[1] *= 10 ** (random.uniform(-0.008, 0.008))
        return self

    def apply_vinyl_texture(self):
        """Виниловая текстура.
        v2: wow уменьшен в 5 раз, щелчки в 10 раз тише."""
        for ch in range(self.audio.shape[0]):
            n = len(self.audio[ch])
            t = np.arange(n) / self.sr

            # Wow: 0.0001 (было 0.0005)
            wow_freq = random.uniform(0.5, 1.5)
            wow = 1.0 + 0.0001 * np.sin(2 * np.pi * wow_freq * t)
            self.audio[ch] = self.audio[ch] * wow.astype(np.float32)

            # Щелчки: в 10 раз реже и тише
            n_crackles = int(n * 0.00001)  # было 0.0001
            for _ in range(n_crackles):
                pos = random.randint(0, n - 3)
                amp = random.uniform(0.0002, 0.001)  # было 0.001-0.005
                self.audio[ch][pos:pos + 1] += random.choice([-1, 1]) * amp

        return self

    def dither(self, bits=24):
        """TPDF дитеринг.
        v2: 24-bit вместо 16-bit — в 256 раз тише."""
        dither_amp = 1.0 / (2 ** bits)
        for ch in range(self.audio.shape[0]):
            noise = (np.random.random(len(self.audio[ch])) +
                     np.random.random(len(self.audio[ch])) - 1.0)
            self.audio[ch] = self.audio[ch] + noise.astype(np.float32) * dither_amp
        return self

    def process(self, settings, log_cb=None):
        """Apply the selected optional post-processing effects."""
        def log(msg):
            if log_cb:
                log_cb(msg)

        log("═" * 50)
        log("Дополнительная постобработка")
        log("═" * 50)

        if settings.get('resample', True):
            intermediate_sr = 96000 if self.sr == 48000 else 48000
            log(f"  ✓ Ресемплинг: {self.sr} → {intermediate_sr} → {self.sr} Hz")
            self.resample_chain(intermediate_sr=intermediate_sr)

        if settings.get('micro_pitch', True):
            cents = max(0.0, min(float(settings.get('pitch_cents', 3)), 8.0))
            log(f"  ✓ Сдвиг высоты тона: случайно ±{cents:g} центов")
            self.micro_pitch_shift(cents)

        if settings.get('micro_tempo', False):
            factor = float(settings.get('tempo_factor', 0.999))
            factor = max(0.997, min(1.003, factor))
            log(f"  ✓ Изменение темпа: коэффициент {factor:.4f}")
            self.micro_time_stretch(factor)

        if settings.get('analog', True):
            warmth = max(0.0, min(float(settings.get('warmth', 0.15)), 0.4))
            noise = float(settings.get('analog_noise', -72))
            log(f"  ✓ Нелинейное насыщение: {warmth:.2f}, фильтрованный шум {noise:g} dB")
            self.add_analog_character(warmth=warmth, noise_level=noise)

        if settings.get('room_tone', True):
            level = min(float(settings.get('room_level', -65)), -50.0)
            log(f"  ✓ Добавление тихого полосового шума: {level:g} dB")
            self.add_room_tone(level=level)

        if settings.get('stereo_humanize', True):
            if self.audio.shape[0] == 2:
                log("  ✓ Небольшая задержка и разница уровня между L/R")
                self.stereo_humanize(amount=0.001)
            else:
                log("  · Stereo-эффект пропущен: вход не является двухканальным")

        if settings.get('vinyl', False):
            log("  ✓ Добавление лёгкой виниловой окраски")
            self.apply_vinyl_texture()

        if settings.get('dither', True):
            log("  ✓ TPDF-дитеринг для 24-bit WAV")
            self.dither(bits=24)

        # Восстановление оригинальной громкости
        current_peak = np.max(np.abs(self.audio))
        if current_peak > 0:
            target_peak = min(self.original_peak, 0.98)
            self.audio = self.audio * (target_peak / current_peak)

        log("═" * 50)
        log("✅ Готово (качество сохранено)")

        return self.audio.T.astype(np.float32), self.sr
# ─────────────────────────────────────────────
#  СТИЛЬ + TOOLTIP
# ─────────────────────────────────────────────
