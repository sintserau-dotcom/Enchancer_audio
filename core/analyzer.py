import os
import numpy as np
from scipy import signal
from shared.audio_io import get_audio_info, load_audio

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
        'compressed':  {'label': '⚠️ Пережатый'},
    }

    def __init__(self, path):
        self.path = path
        self.filename = os.path.basename(path)
        self.file_info = get_audio_info(path)
        self.y, self.sr = load_audio(path, sr=None, mono=True)
        self.y_stereo, _ = load_audio(path, sr=self.sr, mono=False)
        if self.y_stereo.ndim == 1:
            self.y_stereo = np.stack([self.y_stereo, self.y_stereo])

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

        # ── Громкость ──
        r['peak'] = float(np.max(np.abs(self.y)))
        r['peak_db'] = float(20 * np.log10(r['peak'] + 1e-10))
        r['rms'] = float(np.sqrt(np.mean(self.y ** 2)))
        r['rms_db'] = float(20 * np.log10(r['rms'] + 1e-10))
        r['dynamic_range_db'] = r['peak_db'] - r['rms_db']
        r['lufs_approx'] = r['rms_db'] - 0.691

        # RMS по сегментам
        seg_len = int(self.sr * 0.5)
        n_segs = max(1, len(self.y) // seg_len)
        rms_segs = []
        for i in range(n_segs):
            seg = self.y[i * seg_len:(i + 1) * seg_len]
            if len(seg) > 0:
                rms_segs.append(float(np.sqrt(np.mean(seg ** 2))))
        rms_db_segs = 20 * np.log10(np.array(rms_segs) + 1e-10)
        r['rms_min_db'] = float(np.min(rms_db_segs))
        r['rms_max_db'] = float(np.max(rms_db_segs))
        r['loudness_range_db'] = r['rms_max_db'] - r['rms_min_db']

        # ── Спектральный анализ ──
        n_fft = 4096
        freqs, _, stft = signal.stft(self.y, fs=self.sr, nperseg=n_fft, noverlap=n_fft // 2)
        S = np.abs(stft) ** 2
        S_mean = np.mean(S, axis=1)
        total = np.sum(S_mean) + 1e-10

        def band_pct(lo, hi):
            mask = (freqs >= lo) & (freqs < hi)
            return float(np.sum(S_mean[mask]) / total * 100)

        def band_db(lo, hi):
            mask = (freqs >= lo) & (freqs < hi)
            return float(10 * np.log10(np.mean(S_mean[mask]) + 1e-10)) if mask.any() else -100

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

        # Спектральный центроид
        spectral_sum = np.sum(S, axis=0) + 1e-10
        centroid = np.sum(freqs[:, None] * S, axis=0) / spectral_sum
        r['spectral_centroid_hz'] = float(np.mean(centroid))

        # ── Стерео ──
        if self.y_stereo.shape[0] >= 2:
            L = self.y_stereo[0]
            R = self.y_stereo[1]
            ml = min(len(L), len(R))
            L, R = L[:ml], R[:ml]
            r['stereo_corr'] = float(np.corrcoef(L, R)[0, 1]) if np.std(L) > 0 and np.std(R) > 0 else 1.0
            mid = (L + R) / 2
            side = (L - R) / 2
            mid_rms = np.sqrt(np.mean(mid ** 2))
            side_rms = np.sqrt(np.mean(side ** 2))
            r['stereo_width'] = float(side_rms / (mid_rms + 1e-10))
            r['is_mono'] = np.allclose(L, R, atol=1e-6)
        else:
            r['stereo_corr'] = 1.0
            r['stereo_width'] = 0.0
            r['is_mono'] = True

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
        dr = r['dynamic_range_db']

        if dr < 6:
            return 'compressed'
        elif pct_low > 45:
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

        # Клиппинг
        if r['peak_db'] >= -0.1:
            clipped = np.sum(np.abs(self.y) > 0.999)
            issues.append(('danger', '🔴 Клиппинг обнаружен',
                          f'Пик = {r["peak_db"]:.1f} дБ. '
                          f'{clipped} сэмплов обрезаны ({clipped/len(self.y)*100:.2f}%).'))
        elif r['peak_db'] > -1.0:
            issues.append(('warning', '🟡 Почти клиппинг',
                          f'Пик = {r["peak_db"]:.1f} дБ — опасно. Нужен headroom минимум -1 дБ.'))

        # Громкость
        if r['rms_db'] > -8:
            issues.append(('warning', '🟡 Очень громко',
                          f'RMS = {r["rms_db"]:.1f} дБ. Мало headroom, звук может быть сжатым.'))
        elif r['rms_db'] < -24:
            issues.append(('info', '🔵 Тихий трек',
                          f'RMS = {r["rms_db"]:.1f} дБ. Можно усилить на {-14 - r["rms_db"]:.0f} дБ.'))

        # Динамика
        if r['dynamic_range_db'] < 6:
            issues.append(('danger', '🔴 Очень сжатый звук',
                          f'ДД = {r["dynamic_range_db"]:.1f} дБ. Звук как «кирпич».'))
        elif r['dynamic_range_db'] < 9:
            issues.append(('warning', '🟡 Сжатый звук',
                          f'ДД = {r["dynamic_range_db"]:.1f} дБ. Осторожно с компрессором.'))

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
        if r['is_mono']:
            issues.append(('info', '🔵 Файл моно',
                          'Оба канала идентичны. Реверб может добавить пространство.'))
        elif r['stereo_width'] < 0.1:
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

        # EQ рекомендации
        if r['pct_low'] < 15:
            boost = min(6, max(2, (20 - r['pct_low']) * 0.3))
            recs.append(f"📊 Низкие: +{boost:.0f} дБ (сейчас {r['pct_low']:.0f}%, мало)")
        elif r['pct_low'] > 45:
            cut = min(6, (r['pct_low'] - 35) * 0.2)
            recs.append(f"📊 Низкие: -{cut:.0f} дБ (сейчас {r['pct_low']:.0f}%, много)")
        else:
            recs.append(f"📊 Низкие: OK ({r['pct_low']:.0f}%)")

        if r['pct_mid'] > 55:
            cut = min(4, (r['pct_mid'] - 45) * 0.15)
            recs.append(f"📊 Средние: -{cut:.0f} дБ (сейчас {r['pct_mid']:.0f}%, мутно)")
        elif r['pct_mid'] < 30:
            boost = min(3, (35 - r['pct_mid']) * 0.2)
            recs.append(f"📊 Средние: +{boost:.0f} дБ (сейчас {r['pct_mid']:.0f}%, пусто)")
        else:
            recs.append(f"📊 Средние: OK ({r['pct_mid']:.0f}%)")

        if r['pct_high'] < 10:
            boost = min(5, max(2, (15 - r['pct_high']) * 0.4))
            recs.append(f"📊 Верхние: +{boost:.0f} дБ (сейчас {r['pct_high']:.0f}%, глухо)")
        elif r['pct_high'] > 30:
            cut = min(4, (r['pct_high'] - 25) * 0.2)
            recs.append(f"📊 Верхние: -{cut:.0f} дБ (сейчас {r['pct_high']:.0f}%, резко)")
        else:
            recs.append(f"📊 Верхние: OK ({r['pct_high']:.0f}%)")

        recs.append("")

        # Компрессор
        if r['dynamic_range_db'] > 18:
            recs.append(f"📦 Компрессор: порог ~{-(r['dynamic_range_db']-6):.0f} дБ, ratio 3-4")
            recs.append(f"   (ДД = {r['dynamic_range_db']:.1f} дБ — большой)")
        elif r['dynamic_range_db'] < 8:
            recs.append(f"📦 Компрессор: НЕ НУЖЕН (ДД = {r['dynamic_range_db']:.1f} дБ, и так сжат)")
        else:
            recs.append(f"📦 Компрессор: лёгкий, порог ~-18 дБ, ratio 2-3")

        # Лимитер
        recs.append(f"🔊 Лимитер: {'-1.0' if r['peak_db'] > -2 else '-0.5'} дБ")

        return recs

    def _suggest_settings(self, r):
        """Возвращает словарь рекомендуемых значений ползунков."""
        s = {}

        # EQ
        if r['pct_low'] < 15:
            s['eq_bass'] = min(6, max(2, (20 - r['pct_low']) * 0.3))
        elif r['pct_low'] > 45:
            s['eq_bass'] = max(-6, -(r['pct_low'] - 35) * 0.2)
        else:
            s['eq_bass'] = 0

        if r['pct_mid'] > 55:
            s['eq_mid'] = max(-4, -(r['pct_mid'] - 45) * 0.15)
        elif r['pct_mid'] < 30:
            s['eq_mid'] = min(3, (35 - r['pct_mid']) * 0.2)
        else:
            s['eq_mid'] = 0

        if r['pct_high'] < 10:
            s['eq_high'] = min(5, max(2, (15 - r['pct_high']) * 0.4))
        elif r['pct_high'] > 30:
            s['eq_high'] = max(-4, -(r['pct_high'] - 25) * 0.2)
        else:
            s['eq_high'] = 0

        # Компрессор
        if r['dynamic_range_db'] > 12:
            s['comp_threshold'] = max(-40, -(r['dynamic_range_db'] - 4))
            s['comp_ratio'] = min(6, max(2, r['dynamic_range_db'] / 5))
        else:
            s['comp_threshold'] = 0
            s['comp_ratio'] = 2

        # Лимитер
        s['limiter'] = -1.0 if r['peak_db'] > -2 else -0.5

        # Эксайтер
        s['exciter'] = 1.3 if r['pct_high'] < 12 else 1.0

        # Реверб
        s['reverb_wet'] = 0.1 if r['stereo_width'] < 0.1 else 0.0
        s['reverb_room'] = 0.3

        return s


# ─────────────────────────────────────────────
#  ОБРАБОТКА АУДИО
# ─────────────────────────────────────────────
