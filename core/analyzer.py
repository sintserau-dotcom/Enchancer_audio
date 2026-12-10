import os

import numpy as np
from shared.audio_io import get_audio_info, load_audio
from shared.loudness import measure_loudness
from shared.spectral import average_power_spectrum

class TrackAnalyzer:
    """Анализирует трек и даёт рекомендации по обработке.
    Загружает ВЕСЬ файл, показывает РЕАЛЬНЫЕ данные."""

    GENRE_PROFILES = {
        'bass_heavy':  {'label': '🎵 Басовый (хип-хоп/EDM/трэп)'},
        'bright':      {'label': '🎵 Яркий (поп/рок/метал)'},
        'warm':        {'label': '🎵 Тёплый (джаз/соул/R&B)'},
        'balanced':    {'label': '🎵 Сбалансированный'},
        'muddy':       {'label': '⚠️ Мутный (перегруз середины)'},
        'thin':        {'label': '⚠️ Тонкий (не хватает низа)'},
        'harsh':       {'label': '⚠️ Резкий (много верхних)'},
    }

    def __init__(self, path):
        self.path = path
        self.filename = os.path.basename(path)
        self.file_info = get_audio_info(path)
        self.y_stereo, self.sr = load_audio(path, sr=None, mono=False)
        if self.y_stereo.ndim == 1:
            self.y_stereo = self.y_stereo[np.newaxis, :]
        if self.y_stereo.shape[1] < 2:
            raise ValueError("Audio must contain at least two samples")

    def analyze(self):
        """Полный анализ трека. Все данные — реальные измерения."""
        r = {}

        # ── Реальные данные из файла ──
        r['filename'] = self.filename
        r['format'] = self.file_info.format
        r['subtype'] = self.file_info.subtype
        r['channels'] = self.file_info.channels
        r['sr'] = self.file_info.samplerate
        r['duration'] = self.file_info.duration
        r['frames'] = self.file_info.frames

        file_size = os.path.getsize(self.path)
        r['file_size_mb'] = file_size / (1024 * 1024)
        r['bitrate_kbps'] = (file_size * 8) / (r['duration'] * 1000) if r['duration'] > 0 else 0

        # ── Уровень и громкость ──
        # Sample peak / RMS учитывают все каналы и не теряют сигнал при
        # противофазном стерео. Crest factor не выдаём за динамический диапазон.
        r['peak'] = float(np.max(np.abs(self.y_stereo)))
        r['peak_db'] = float(20 * np.log10(r['peak'] + 1e-10))
        r['over_full_scale_samples'] = int(np.count_nonzero(np.abs(self.y_stereo) > 1.0))
        r['rms'] = float(np.sqrt(np.mean(self.y_stereo ** 2)))
        r['rms_db'] = float(20 * np.log10(r['rms'] + 1e-10))
        r['crest_factor_db'] = r['peak_db'] - r['rms_db']

        # LUFS / LRA рассчитываются по BS.1770 / EBU R 128 через pyloudnorm.
        # Для коротких и многоканальных файлов без известной раскладки метрика
        # не определена — helper возвращает NaN вместо сомнительной оценки.
        loudness_audio = self.y_stereo.T
        r['lufs_integrated'], r['loudness_range_lu'] = measure_loudness(
            loudness_audio, self.sr)

        # ── Усреднённый спектр по всему файлу ──
        freqs = None
        S_mean = None
        for channel in self.y_stereo:
            channel_freqs, power = average_power_spectrum(channel, self.sr)
            if freqs is None:
                freqs = channel_freqs
                S_mean = np.zeros_like(power)
            S_mean += power
        S_mean /= self.y_stereo.shape[0]
        total = np.sum(S_mean) + 1e-10

        def band_mask(lo, hi):
            mask = (freqs >= lo) & (freqs < hi)
            if hi > freqs[-1]:
                mask &= freqs <= freqs[-1]
            return mask

        def band_pct(lo, hi):
            mask = band_mask(lo, hi)
            return float(np.sum(S_mean[mask]) / total * 100) if mask.any() else float("nan")

        def band_db(lo, hi):
            mask = band_mask(lo, hi)
            return float(10 * np.log10(np.mean(S_mean[mask]) + 1e-10)) if mask.any() else float("nan")

        # Детальные полосы
        for key, name, lo, hi in [
            ('band_sub_bass', '20-60 Гц', 20, 60),
            ('band_bass', '60-250 Гц', 60, 250),
            ('band_low_mid', '250-500 Гц', 250, 500),
            ('band_mid', '500-2к Гц', 500, 2000),
            ('band_high_mid', '2к-6к Гц', 2000, 6000),
            ('band_high', '6к-12к Гц', 6000, 12000),
            ('band_air', '12к-20к Гц', 12000, 20000),
        ]:
            r[key] = {'range': name, 'pct': band_pct(lo, hi), 'db': band_db(lo, hi)}

        r['pct_low'] = band_pct(20, 250)
        r['pct_mid'] = band_pct(250, 6000)
        r['pct_high'] = band_pct(6000, 20000)

        # Спектральный центроид по усреднённой мощности всего файла.
        r['spectral_centroid_hz'] = float(
            np.sum(freqs * S_mean) / (np.sum(S_mean) + 1e-10))

        # ── Mono / stereo ──
        if self.y_stereo.shape[0] == 2:
            L, R = self.y_stereo
            r['stereo_corr'] = (
                float(np.corrcoef(L, R)[0, 1])
                if np.std(L) > 0 and np.std(R) > 0 else 1.0
            )
            mid = (L + R) / 2
            side = (L - R) / 2
            mid_rms = np.sqrt(np.mean(mid ** 2))
            side_rms = np.sqrt(np.mean(side ** 2))
            r['stereo_width'] = float(side_rms / (mid_rms + 1e-10))
            r['is_mono'] = np.allclose(L, R, atol=1e-6)
        elif self.y_stereo.shape[0] == 1:
            r['stereo_corr'] = 1.0
            r['stereo_width'] = 0.0
            r['is_mono'] = True
        else:
            # Without a declared surround layout, do not treat an arbitrary
            # channel pair as a stereo image or apply stereo recommendations.
            r['stereo_corr'] = float("nan")
            r['stereo_width'] = float("nan")
            r['is_mono'] = False

        # ── Определение характера ──
        r['character'] = self._detect_character(r)

        # ── Проблемы ──
        r['issues'] = self._detect_issues(r)

        # ── Рекомендации ──
        r['recommendations'] = self._make_recommendations(r)
        r['suggested_settings'] = self._suggest_settings(r)

        return r

    def _detect_character(self, r):
        """Определяет характер звучания на основе реальных измерений."""
        pct_low = r['pct_low']
        pct_mid = r['pct_mid']
        pct_high = r['pct_high']
        if pct_low > 45:
            return 'bass_heavy'
        elif pct_high > 30:
            return 'harsh' if pct_low < 15 else 'bright'
        elif pct_mid > 55 and pct_high < 15:
            return 'muddy'
        elif pct_low < 15:
            return 'thin'
        elif pct_low > 25 and pct_high < 18:
            return 'warm'
        else:
            return 'balanced'

    def _detect_issues(self, r):
        issues = []

        # Пиковый уровень не доказывает наличие клиппинга; отдельно отмечаем
        # только сэмплы, вышедшие за 0 dBFS, и предупреждаем о малом headroom.
        if r['over_full_scale_samples']:
            issues.append(('danger', '🔴 Сэмплы выше 0 dBFS',
                          f'{r["over_full_scale_samples"]} сэмплов превышают full scale.'))
        elif r['peak_db'] >= -0.1:
            issues.append(('warning', '🟡 Пик близок к 0 dBFS',
                          f'Пиковый уровень = {r["peak_db"]:.1f} дБFS. Это не подтверждает клиппинг, '
                          'но оставляет почти нулевой запас.'))
        elif r['peak_db'] > -1.0:
            issues.append(('info', '🔵 Малый запас по пику',
                          f'Пиковый уровень = {r["peak_db"]:.1f} дБFS.'))

        # Уровень сигнала — не диагноз компрессии.
        if np.isfinite(r['lufs_integrated']) and r['lufs_integrated'] > -8:
            issues.append(('warning', '🟡 Высокая интегральная громкость',
                          f'Громкость = {r["lufs_integrated"]:.1f} LUFS.'))
        elif np.isfinite(r['lufs_integrated']) and r['lufs_integrated'] < -24:
            issues.append(('info', '🔵 Низкая интегральная громкость',
                          f'Громкость = {r["lufs_integrated"]:.1f} LUFS.'))

        # Спектр
        if r['pct_low'] < 12:
            issues.append(('info', '🔵 Мало низких частот',
                          f'НЧ = {r["pct_low"]:.0f}% энергии. Звук тонкий. +3-6 дБ на 120 Гц.'))
        elif r['pct_low'] > 50:
            issues.append(('warning', '🟡 Перебор низких',
                          f'НЧ = {r["pct_low"]:.0f}% энергии. Может гудеть. -2-5 дБ.'))

        if r['pct_high'] < 8:
            issues.append(('info', '🔵 Мало верхних частот',
                          f'ВЧ = {r["pct_high"]:.0f}% энергии. Звук глухой. +3-5 дБ на 6 кГц.'))
        elif r['pct_high'] > 35:
            issues.append(('warning', '🟡 Резкие верхние',
                          f'ВЧ = {r["pct_high"]:.0f}% энергии. Может резать ухо. -2-4 дБ.'))

        if r['pct_mid'] > 55:
            issues.append(('info', '🔵 Перегруз середины',
                          f'СЧ = {r["pct_mid"]:.0f}% энергии. Звук мутный. -2-3 дБ на 1 кГц.'))

        # Стерео
        if r['channels'] == 1:
            issues.append(('info', '🔵 Файл моно',
                          'Исходный файл содержит один канал.'))
        elif r['channels'] == 2 and r['is_mono']:
            issues.append(('info', '🔵 Каналы идентичны',
                          'Файл фактически моно; реверб может добавить пространство.'))
        elif r['channels'] == 2 and r['stereo_width'] < 0.1:
            issues.append(('info', '🔵 Очень узкое стерео',
                          f'Ширина = {r["stereo_width"]:.2f}. Почти моно.'))

        if r['sr'] < 44100:
            issues.append(('warning', '🟡 Низкая частота дискретизации',
                          f'{r["sr"]} Гц — ниже CD (44100). Верхние ограничены {r["sr"]//2} Гц.'))

        if not issues:
            issues.append(('good', '🟢 Отлично!', 'Серьёзных проблем не обнаружено.'))

        return issues

    def _make_recommendations(self, r):
        recs = []
        char = r['character']
        profile = self.GENRE_PROFILES.get(char, self.GENRE_PROFILES['balanced'])
        recs.append(f"🎵 Характер звучания: {profile.get('label', char)}")
        recs.append("")

        # EQ recommendations only use bands represented by the source sample rate.
        low = r['pct_low']
        if not np.isfinite(low):
            recs.append("📊 Низкие: н/д (частотные данные недоступны)")
        elif low < 15:
            boost = min(6, max(2, (20 - low) * 0.3))
            recs.append(f"📊 Низкие: +{boost:.0f} дБ (сейчас {low:.0f}%, мало)")
        elif low > 45:
            cut = min(6, (low - 35) * 0.2)
            recs.append(f"📊 Низкие: -{cut:.0f} дБ (сейчас {low:.0f}%, много)")
        else:
            recs.append(f"📊 Низкие: OK ({low:.0f}%)")

        mid = r['pct_mid']
        if not np.isfinite(mid):
            recs.append("📊 Средние: н/д (частотные данные недоступны)")
        elif mid > 55:
            cut = min(4, (mid - 45) * 0.15)
            recs.append(f"📊 Средние: -{cut:.0f} дБ (сейчас {mid:.0f}%, мутно)")
        elif mid < 30:
            boost = min(3, (35 - mid) * 0.2)
            recs.append(f"📊 Средние: +{boost:.0f} дБ (сейчас {mid:.0f}%, пусто)")
        else:
            recs.append(f"📊 Средние: OK ({mid:.0f}%)")

        high = r['pct_high']
        if not np.isfinite(high):
            recs.append("📊 Верхние: н/д (частотная полоса недоступна при этой частоте дискретизации)")
        elif high < 10:
            boost = min(5, max(2, (15 - high) * 0.4))
            recs.append(f"📊 Верхние: +{boost:.0f} дБ (сейчас {high:.0f}%, глухо)")
        elif high > 30:
            cut = min(4, (high - 25) * 0.2)
            recs.append(f"📊 Верхние: -{cut:.0f} дБ (сейчас {high:.0f}%, резко)")
        else:
            recs.append(f"📊 Верхние: OK ({high:.0f}%)")

        recs.append("")

        # Простые уровневые метрики не позволяют надёжно назначить компрессию.
        recs.append("📦 Компрессор: автоматический порог не предлагается; оцените на слух.")

        # Лимитер
        recs.append(f"🔊 Лимитер: {'-1.0' if r['peak_db'] > -2 else '-0.5'} дБ")

        return recs

    def _suggest_settings(self, r):
        """Возвращает словарь рекомендуемых значений ползунков."""
        s = {}

        # EQ
        low = r['pct_low']
        if not np.isfinite(low):
            s['eq_bass'] = 0
        elif low < 15:
            s['eq_bass'] = min(6, max(2, (20 - low) * 0.3))
        elif low > 45:
            s['eq_bass'] = max(-6, -(low - 35) * 0.2)
        else:
            s['eq_bass'] = 0

        mid = r['pct_mid']
        if not np.isfinite(mid):
            s['eq_mid'] = 0
        elif mid > 55:
            s['eq_mid'] = max(-4, -(mid - 45) * 0.15)
        elif mid < 30:
            s['eq_mid'] = min(3, (35 - mid) * 0.2)
        else:
            s['eq_mid'] = 0

        high = r['pct_high']
        if not np.isfinite(high):
            s['eq_high'] = 0
        elif high < 10:
            s['eq_high'] = min(5, max(2, (15 - high) * 0.4))
        elif high > 30:
            s['eq_high'] = max(-4, -(high - 25) * 0.2)
        else:
            s['eq_high'] = 0

        # Не включаем компрессор автоматически на основании одного числа.
        s['comp_threshold'] = 0
        s['comp_ratio'] = 2

        # Лимитер
        s['limiter'] = -1.0 if r['peak_db'] > -2 else -0.5

        # Gain намеренно нейтральный: он не является эксайтером.
        s['output_gain_db'] = 0.0

        # Реверб
        s['reverb_wet'] = (
            0.1 if np.isfinite(r['stereo_width']) and r['stereo_width'] < 0.1 else 0.0
        )
        s['reverb_room'] = 0.3

        return s


# ─────────────────────────────────────────────
#  ОБРАБОТКА АУДИО
# ─────────────────────────────────────────────
