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
        'muddy':       {'label': '⚠️ Мутный (накопление 200-500 Гц)'},
        'thin':        {'label': '⚠️ Тонкий (не хватает низа)'},
        'dull':        {'label': '⚠️ Тёмный (спад выше 6 кГц)'},
        'harsh':       {'label': '⚠️ Резкий (перебор 2-5 кГц)'},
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
        if not np.isfinite(self.y_stereo).all():
            raise ValueError(
                "Audio contains NaN or infinite samples; repair the file first"
            )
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

        # ── Тональный баланс относительно опорной полосы 500 Гц – 2 кГц ──
        #
        # Доли энергии полос почти бесполезны для музыки: широкие полосы
        # (250 Гц–6 кГц) забирают десятки процентов у любой записи, а узкие
        # верхние — доли процента из-за естественного спада спектра. Поэтому
        # диагноз строится на уровнях в дБ относительно середины, а «доля
        # энергии» остаётся только как справочная величина.
        reference_db = band_db(500, 2000)
        r['reference_band_db'] = reference_db

        def rel_db(lo, hi):
            value = band_db(lo, hi)
            if not np.isfinite(value) or not np.isfinite(reference_db):
                return float("nan")
            return float(value - reference_db)

        r['balance'] = {
            'sub_db': rel_db(20, 80),
            'low_db': rel_db(80, 250),
            'mud_db': rel_db(200, 500),
            'low_mid_db': rel_db(250, 800),
            'presence_db': rel_db(2000, 5000),
            'high_db': rel_db(6000, 12000),
            'air_db': rel_db(12000, 18000),
            'tilt_db': (
                float(band_db(1000, 3000) - band_db(6000, 12000))
                if np.isfinite(band_db(1000, 3000)) and np.isfinite(band_db(6000, 12000))
                else float("nan")
            ),
        }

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

    # Пороговые значения откалиброваны на наборе реальных записей (18 файлов
    # из тестового набора librosa, 20-25 с каждый) и выражены в дБ
    # относительно полосы 500 Гц - 2 кГц. Доли энергии для диагностики
    # больше не используются: у любой плотной музыки они почти одинаковы.
    BALANCE_THRESHOLDS = {
        'mud_db': 10.0,          # 200-500 Гц выше середины => мутность
        'low_db': 14.0,          # 80-250 Гц выше середины => перебор низа
        'sub_db': 6.0,           # 20-80 Гц выше 80-250 Гц => гул/бубнение
        'tilt_db': 30.0,         # спад 1k-3k к 6k-12k => глухой верх
        'harsh_db': 1.0,         # 2k-5k ВЫШЕ середины => резкость (pink-тilt даёт -5)
        'presence_low_db': -6.0, # 2k-5k заметно ниже середины => заваленная подача
        'air_db': -15.0,         # 12k-18k сильно ниже третичной октавы
    }

    def _detect_character(self, r):
        """Определяет характер звучания по тональному балансу в дБ."""
        b = r.get('balance') or {}
        mud = b.get('mud_db', float("nan"))
        low = b.get('low_db', float("nan"))
        tilt = b.get('tilt_db', float("nan"))
        harsh = b.get('presence_db', float("nan"))
        thr = self.BALANCE_THRESHOLDS

        if np.isfinite(mud) and mud > thr['mud_db']:
            return 'muddy'
        if np.isfinite(harsh) and harsh > thr['harsh_db']:
            return 'harsh'
        if np.isfinite(low) and low > thr['low_db']:
            return 'bass_heavy'
        if np.isfinite(tilt) and tilt > thr['tilt_db']:
            return 'thin' if (np.isfinite(low) and low < 0) else 'dull'
        if np.isfinite(tilt) and tilt < -6.0:
            return 'bright'
        return 'balanced'

    def _detect_issues(self, r):
        issues = []
        b = r.get('balance') or {}
        thr = self.BALANCE_THRESHOLDS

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

        if r['peak_db'] < -60.0:
            issues.append(('warning', '🟡 Файл почти беззвучный',
                          f'Пиковый уровень = {r["peak_db"]:.1f} дБFS. '
                          'Тональные метрики на таком уровне недостоверны.'))

        # Тональный баланс (дБ относительно 500 Гц - 2 кГц)
        mud = b.get('mud_db', float("nan"))
        if np.isfinite(mud) and mud > thr['mud_db']:
            issues.append(('warning', '🟡 Мутность в области 200-500 Гц',
                          f'Уровень 200-500 Гц на {mud:.1f} дБ выше середины. '
                          'Звук может быть вязким/гудящим.'))

        low = b.get('low_db', float("nan"))
        if np.isfinite(low) and low < -14:
            issues.append(('info', '🔵 Мало низких частот',
                          f'Уровень 80-250 Гц на {low:.1f} дБ ниже середины. '
                          'Звук тонкий; подъём 2-4 дБ у 120 Гц возможен, если это нужно по стилю.'))
        elif np.isfinite(low) and low > thr['low_db']:
            issues.append(('warning', '🟡 Перебор низких частот',
                          f'Уровень 80-250 Гц на {low:.1f} дБ выше середины. '
                          'Может гудеть на больших колонках.'))

        sub = b.get('sub_db', float("nan"))
        if np.isfinite(sub) and sub > thr['sub_db']:
            issues.append(('warning', '🟡 Выраженный саб-бас',
                          f'20-80 Гц на {sub:.1f} дБ выше 80-250 Гц. '
                          'На малых колонках это съедает запас и не слышно.'))

        tilt = b.get('tilt_db', float("nan"))
        if np.isfinite(tilt) and tilt > thr['tilt_db']:
            issues.append(('info', '🔵 Глухой верх',
                          f'Полоса 1-3 кГц на {tilt:.1f} дБ громче 6-12 кГц. '
                          'Это естественный спад для акустической музыки, но для современного '
                          'сведения может быть тёмным. Проверяйте на слух, а не только по цифре.'))

        harsh = b.get('presence_db', float("nan"))
        if np.isfinite(harsh) and harsh > thr['harsh_db']:
            issues.append(('warning', '🟡 Резкая подача (2-5 кГц)',
                          f'Полоса 2-5 кГц на {harsh:.1f} дБ выше середины. '
                          'Может резать слух на вокале и тарелках.'))

        if r['channels'] == 1:
            issues.append(('info', '🔵 Файл моно',
                          'Исходный файл содержит один канал.'))
        elif r['channels'] == 2 and r['is_mono']:
            issues.append(('info', '🔵 Каналы идентичны',
                          'Файл фактически моно; реверб может добавить пространство.'))
        elif r['channels'] == 2 and r['stereo_width'] < 0.1:
            issues.append(('info', '🔵 Очень узкое стерео',
                          f'Ширина = {r["stereo_width"]:.2f}. Почти моно.'))
        if r['channels'] == 2 and np.isfinite(r['stereo_corr']) and r['stereo_corr'] < -0.5:
            issues.append(('warning', '🟡 Противофаза каналов',
                          f'Корреляция L/R = {r["stereo_corr"]:.2f}. '
                          'В моно часть энергии исчезнет; проверьте фазу микрофонов/сведения.'))

        if r['sr'] < 44100:
            issues.append(('warning', '🟡 Низкая частота дискретизации',
                          f'{r["sr"]} Гц — ниже CD (44100). Верхние ограничены {r["sr"]//2} Гц.'))

        if not issues:
            issues.append(('good', '🟢 Отлично!', 'Серьёзных проблем не обнаружено.'))

        return issues

    @staticmethod
    def _db_suggestion(value, high_limit, low_limit, high_cut, low_boost,
                       dead_zone=1.0):
        """Ограниченная по знаку и величине поправка в дБ."""
        if not np.isfinite(value):
            return 0.0
        if value > high_limit + dead_zone:
            return round(-min(high_cut, (value - high_limit) * 0.4), 1)
        if value < low_limit - dead_zone:
            return round(min(low_boost, (low_limit - value) * 0.4), 1)
        return 0.0

    def _make_recommendations(self, r):
        recs = []
        char = r['character']
        profile = self.GENRE_PROFILES.get(char, self.GENRE_PROFILES['balanced'])
        recs.append(f"🎵 Характер звучания: {profile.get('label', char)}")
        recs.append("")
        b = r.get('balance') or {}
        thr = self.BALANCE_THRESHOLDS

        mud = b.get('mud_db', float("nan"))
        if not np.isfinite(mud):
            recs.append("📊 200-500 Гц: н/д (частотные данные недоступны)")
        elif mud > thr['mud_db']:
            cut = min(3.0, (mud - thr['mud_db']) * 0.4)
            recs.append(f"📊 200-500 Гц: -{cut:.0f} дБ (на {mud:.1f} дБ выше середины, мутно)")
        else:
            recs.append(f"📊 200-500 Гц: OK ({mud:+.1f} дБ к середине)")

        low = b.get('low_db', float("nan"))
        if not np.isfinite(low):
            recs.append("📊 80-250 Гц: н/д")
        elif low > thr['low_db']:
            cut = min(4.0, (low - thr['low_db']) * 0.4)
            recs.append(f"📊 80-250 Гц: -{cut:.0f} дБ (на {low:.1f} дБ выше середины)")
        elif low < -14:
            boost = min(4.0, (-14 - low) * 0.4)
            recs.append(f"📊 80-250 Гц: +{boost:.0f} дБ (на {low:.1f} дБ ниже середины, тонко)")
        else:
            recs.append(f"📊 80-250 Гц: OK ({low:+.1f} дБ к середине)")

        tilt = b.get('tilt_db', float("nan"))
        if not np.isfinite(tilt):
            recs.append("📊 6-12 кГц: н/д (полоса выше Найквиста)")
        elif tilt > thr['tilt_db']:
            boost = min(3.0, (tilt - thr['tilt_db']) * 0.3)
            recs.append(f"📊 6-12 кГц: +{boost:.0f} дБ (спад {tilt:.1f} дБ от 1-3 кГц, глухо)")
        elif tilt < -6:
            cut = min(3.0, (-6 - tilt) * 0.3)
            recs.append(f"📊 6-12 кГц: -{cut:.0f} дБ (на {-tilt:.1f} дБ ярче 1-3 кГц, резко)")
        else:
            recs.append(f"📊 6-12 кГц: OK (спад {tilt:.1f} дБ — нормальный наклон)")

        recs.append("")
        recs.append("📦 Компрессор: автоматический порог не предлагается; оцените на слух.")
        recs.append(f"🔊 Лимитер: {'-1.0' if r['peak_db'] > -2 else '-0.5'} дБ")
        return recs

    def _suggest_settings(self, r):
        """Возвращает словарь рекомендуемых значений ползунков."""
        s = {}
        b = r.get('balance') or {}
        thr = self.BALANCE_THRESHOLDS

        # EQ: подъём/срез считается от уровня в дБ относительно середины,
        # а не от доли энергии, и ограничен по величине.
        low = b.get('low_db', float("nan"))
        s['eq_bass'] = self._db_suggestion(
            low, high_limit=thr['low_db'], low_limit=-14.0,
            high_cut=4.0, low_boost=4.0,
        )

        mud = b.get('mud_db', float("nan"))
        s['eq_mid'] = self._db_suggestion(
            mud, high_limit=thr['mud_db'], low_limit=float("-inf"),
            high_cut=3.0, low_boost=0.0,
        )

        tilt = b.get('tilt_db', float("nan"))
        s['eq_high'] = self._db_suggestion(
            tilt, high_limit=thr['tilt_db'], low_limit=-6.0,
            high_cut=3.0, low_boost=3.0,
        )

        # Не включаем компрессор автоматически на основании одного числа.
        s['comp_threshold'] = 0
        s['comp_ratio'] = 2
        s['limiter'] = -1.0 if r['peak_db'] > -2 else -0.5
        s['output_gain_db'] = 0.0
        s['reverb_wet'] = (
            0.1 if np.isfinite(r['stereo_width']) and r['stereo_width'] < 0.1 else 0.0
        )
        s['reverb_room'] = 0.3
        return s

# ─────────────────────────────────────────────
#  ОБРАБОТКА АУДИО
# ─────────────────────────────────────────────
