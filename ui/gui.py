import os
import subprocess
import tempfile
import threading
import time as _time
import logging
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

import librosa
import numpy as np

try:
    import pygame
    pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
    PLAYER = "pygame"
except Exception:
    pygame = None
    PLAYER = None

try:
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure
    HAS_MPL = True
except Exception:
    FigureCanvasTkAgg = None
    Figure = None
    HAS_MPL = False

from ui.theme import Theme
from ui.tooltip import ToolTip

from core.analyzer import TrackAnalyzer
from core.restorer import AudioRestorer
from core.realtime_eq import RealtimeEQ
from core.separator import AIStemSeparator
from core.antidetect import AntiDetectProcessor
from shared.audio_io import get_audio_duration, load_audio, write_audio
from shared.system_check import run_system_check

LOGGER = logging.getLogger(__name__)

class AudioEnhancerGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("🎵 Audio Restorer + AI")
        self.root.geometry("1200x920")
        self.root.minsize(1100, 800)
        Theme.apply(root)
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        # ── Пути ──
        self.input_path = tk.StringVar()
        self.output_path = tk.StringVar()
        self.ai_input_path = tk.StringVar()
        self.ai_output_folder = tk.StringVar(value="./separated")
        self.ai_model_var = tk.StringVar(value="htdemucs")

        # ── Восстановление ──
        self.noise_reduction = tk.BooleanVar(value=False)
        self.noise_prop = tk.DoubleVar(value=0.3)
        self.gate_enabled = tk.BooleanVar(value=False)
        self.gate_threshold = tk.DoubleVar(value=-60)
        self.gate_ratio = tk.DoubleVar(value=2)
        self.deesser = tk.BooleanVar(value=False)

        # ── Улучшение ──
        self.eq_bass_gain = tk.DoubleVar(value=0.0)
        self.eq_mid_gain = tk.DoubleVar(value=0.0)
        self.eq_high_gain = tk.DoubleVar(value=0.0)
        self.compressor_threshold = tk.DoubleVar(value=-18)
        self.compressor_ratio = tk.DoubleVar(value=3)
        self.exciter_drive = tk.DoubleVar(value=1.0)
        self.reverb_wet = tk.DoubleVar(value=0.0)
        self.reverb_room_size = tk.DoubleVar(value=0.3)
        self.limiter_threshold = tk.DoubleVar(value=-0.5)

        # ── Микшер ──
        self.stem_paths = {}
        self.stem_volumes = {}
        for stem in ['vocals', 'drums', 'bass', 'other']:
            self.stem_paths[stem] = tk.StringVar()
            self.stem_volumes[stem] = tk.DoubleVar(value=1.0)
        self.mix_output_path = tk.StringVar()

        # ── Антидетект ──
        self.ad_input = tk.StringVar()
        self.ad_output = tk.StringVar()
        self.ad_strip_meta = tk.BooleanVar(value=True)
        self.ad_resample = tk.BooleanVar(value=True)
        self.ad_micro_pitch = tk.BooleanVar(value=True)
        self.ad_pitch_cents = tk.DoubleVar(value=5)
        self.ad_micro_tempo = tk.BooleanVar(value=False)
        self.ad_tempo_factor = tk.DoubleVar(value=0.998)
        self.ad_analog = tk.BooleanVar(value=True)
        self.ad_warmth = tk.DoubleVar(value=0.3)
        self.ad_room = tk.BooleanVar(value=True)
        self.ad_room_level = tk.DoubleVar(value=-55)
        self.ad_stereo = tk.BooleanVar(value=True)
        self.ad_vinyl = tk.BooleanVar(value=False)
        self.ad_dither = tk.BooleanVar(value=True)

        # ── Анализ ──
        self.analyze_path = tk.StringVar()
        self._suggested = None

        # ── Плеер ──
        self._playing = False
        self._play_id = 0
        self._ab_mode = "original"
        self._seek_var = tk.DoubleVar(value=0)
        self._duration = 0.0
        self._seek_updating = False
        self._last_position = 0.0
        self._play_start_time = 0.0
        self._play_offset = 0.0

        # ── Realtime EQ ──
        self._rteq = RealtimeEQ()
        self._rteq_playing = False
        self._rteq_play_id = 0
        self._rteq_position = 0.0
        self._rteq_start = 0.0
        self._rteq_offset = 0.0
        self._rteq_debounce_id = None
        self._rteq_auto = tk.BooleanVar(value=True)
        self._busy_tasks = set()

        # ══ СТРОИТЬ UI ТОЛЬКО ПОСЛЕ ВСЕХ ПЕРЕМЕННЫХ ══
        self._build_ui()

    # ── Утилиты ────────────────────────────────
    def _ui(self, fn, *a, **kw):
        self.root.after(0, lambda: fn(*a, **kw))

    def _status(self, msg, color=Theme.FG_DIM):
        self._ui(self.status_bar.config, text=f"  {msg}", foreground=color)

    def _begin_task(self, name):
        if name in self._busy_tasks:
            self._status("Задача уже выполняется", Theme.WARN)
            return False
        self._busy_tasks.add(name)
        return True

    def _end_task(self, name):
        self._busy_tasks.discard(name)

    @staticmethod
    def _fmt(s):
        s = int(s)
        return f"{s // 60}:{s % 60:02d}"

    def _show_pb(self, bar):
        bar.pack(fill=tk.X, pady=4)
        bar.start(12)

    def _hide_pb(self, bar):
        bar.stop()
        bar.pack_forget()

    def _browse(self, var):
        f = filedialog.askopenfilename(filetypes=[("Audio", "*.mp3 *.wav *.flac *.ogg *.m4a")])
        if f:
            var.set(f)

    def _pick_input(self):
        f = filedialog.askopenfilename(filetypes=[("Audio", "*.mp3 *.wav *.flac")])
        if f:
            self.input_path.set(f)
            self.output_path.set(os.path.splitext(f)[0] + "_restored.wav")

    def _pick_output(self):
        f = filedialog.asksaveasfilename(defaultextension=".wav", filetypes=[("WAV", "*.wav")])
        if f:
            self.output_path.set(f)

    # ── Построение интерфейса ──────────────────
    def _build_ui(self):
        nb = ttk.Notebook(self.root)
        nb.grid(row=0, column=0, sticky="nsew", padx=10, pady=(10, 0))
        self.notebook = nb

        for attr, title, builder in [
            ("restore_frame", "🧹 Восстановление", self._tab_restore),
            ("enhance_frame", "✨ Улучшение", self._tab_enhance),
            ("player_frame", "🎧 Плеер A/B", self._tab_player),
            ("ai_frame", "🤖 AI Стемы", self._tab_ai),
            ("mix_frame", "🎚 Сведение", self._tab_mix),
            ("analyze_frame", "🔍 Анализ", self._tab_analyze),
            ("ad_frame", "🔒 Анти-детект", self._tab_antidetect),
            ("system_frame", "🧪 Система", self._tab_system),
        ]:
            f = ttk.Frame(nb)
            setattr(self, attr, f)
            nb.add(f, text=title)
            builder()

        self.status_bar = ttk.Label(self.root, text="  Готов к работе",
                                    style="Status.TLabel", anchor=tk.W)
        self.status_bar.grid(row=1, column=0, sticky="ew", padx=10, pady=6)

    # ═══════════════════════════════════════════
    #  TAB 1 — ВОССТАНОВЛЕНИЕ
    # ═══════════════════════════════════════════
    def _tab_restore(self):
        c = ttk.Frame(self.restore_frame, padding=16)
        c.pack(fill=tk.BOTH, expand=True)

        ttk.Label(c, text="Удаление артефактов Suno AI",
                  style="Header.TLabel").pack(anchor=tk.W, pady=(0, 2))
        ttk.Label(c, text="Мягкая очистка: шум, щелчки, сибилянты — с сохранением яркости",
                  style="Sub.TLabel").pack(anchor=tk.W, pady=(0, 12))

        # Файлы
        ff = ttk.LabelFrame(c, text="  📁  Файлы  ", padding=10)
        ff.pack(fill=tk.X, pady=6)
        ff.columnconfigure(1, weight=1)
        for r, (lbl, var, cmd, tip) in enumerate([
            ("Вход:", self.input_path, self._pick_input,
             "Исходный файл (MP3, WAV, FLAC)"),
            ("Выход:", self.output_path, self._pick_output,
             "Результат WAV 16-bit"),
        ]):
            l = ttk.Label(ff, text=lbl, width=8)
            l.grid(row=r, column=0, sticky=tk.W, pady=5)
            ToolTip(l, tip)
            ttk.Entry(ff, textvariable=var).grid(row=r, column=1, padx=6, sticky=tk.EW)
            ttk.Button(ff, text="…", width=4, command=cmd).grid(row=r, column=2)

        # Параметры
        pf = ttk.LabelFrame(c, text="  ⚙  Параметры обработки  ", padding=10)
        pf.pack(fill=tk.X, pady=8)
        pf.columnconfigure(1, weight=1)

        cb1 = ttk.Checkbutton(pf, text="Шумоподавление", variable=self.noise_reduction)
        cb1.grid(row=0, columnspan=4, sticky=tk.W, pady=3)
        ToolTip(cb1, "Убирает фоновый шум.\nБезопасно при 0.2-0.4")

        self._slider_row(pf, 1, "Сила:", self.noise_prop, 0, 1,
                         "0.2-0.3=деликатно\n0.4-0.5=средне\n0.6+=агрессивно")

        cb2 = ttk.Checkbutton(pf, text="Noise Gate", variable=self.gate_enabled)
        cb2.grid(row=2, columnspan=4, sticky=tk.W, pady=3)
        ToolTip(cb2, "Заглушает тишину между звуками")

        self._slider_row(pf, 3, "Порог (дБ):", self.gate_threshold, -80, -10,
                         "-70=выключен\n-50=мягко\n-30=агрессивно")

        cb3 = ttk.Checkbutton(pf, text="Деэссер (убирает «с» и «ш»)", variable=self.deesser)
        cb3.grid(row=4, columnspan=4, sticky=tk.W, pady=3)
        ToolTip(cb3, "Убирает резкие свистящие.\n-4 дБ на 7 кГц")

        # Подсказка
        ttk.Label(c, text="💡 Для яркости: шумоподавление ≤0.4, Gate ≥ -65 дБ",
                  style="Hint.TLabel").pack(anchor=tk.W, pady=8)

        # Кнопка
        bf = ttk.Frame(c)
        bf.pack(pady=14)
        self.restore_btn = ttk.Button(bf, text="🚀  Запустить восстановление",
                                      command=self._do_restore, width=28)
        self.restore_btn.pack()
        ToolTip(self.restore_btn, "Применить шумоподавление, Gate, деэссер\nи сохранить результат")
        self.restore_pb = ttk.Progressbar(c, mode="indeterminate")

    def _slider_row(self, parent, row, label, var, lo, hi, tooltip=""):
        lbl = ttk.Label(parent, text=label, width=14)
        lbl.grid(row=row, column=0, sticky=tk.W, padx=(20, 0))
        if tooltip:
            ToolTip(lbl, tooltip)

        sl = ttk.Scale(parent, variable=var, from_=lo, to=hi, orient=tk.HORIZONTAL)
        sl.grid(row=row, column=1, sticky=tk.EW, padx=6, pady=4)
        if tooltip:
            ToolTip(sl, tooltip)

        ttk.Label(parent, textvariable=var, width=6,
                  style="Val.TLabel").grid(row=row, column=2, padx=4)

    # ═══════════════════════════════════════════
    #  TAB 2 — УЛУЧШЕНИЕ (REALTIME EQ)
    # ═══════════════════════════════════════════
    def _tab_enhance(self):
        c = ttk.Frame(self.enhance_frame, padding=16)
        c.pack(fill=tk.BOTH, expand=True)
        c.columnconfigure(0, weight=1)

        ttk.Label(c, text="Улучшение (Realtime EQ)",
                  style="Header.TLabel").pack(anchor=tk.W)
        ttk.Label(c, text="Двигайте ползунки — звук обновляется автоматически при воспроизведении",
                  style="Sub.TLabel").pack(anchor=tk.W, pady=(0, 10))

        main = ttk.Frame(c)
        main.pack(fill=tk.BOTH, expand=True)
        main.columnconfigure(0, weight=3)
        main.columnconfigure(1, weight=1)

        # ── Левая часть — слайдеры ──
        left = ttk.Frame(main)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        groups = [
            ("🎚 Эквалайзер", [
                ("Низкие 120 Гц", self.eq_bass_gain, -12, 12,
                 "Басы. Минус=убрать гул, плюс=глубина"),
                ("Средние 1 кГц", self.eq_mid_gain, -12, 12,
                 "Голос/гитара. Много=гнусаво, мало=пусто"),
                ("Высокие 6 кГц", self.eq_high_gain, -12, 12,
                 "Яркость/воздух. Прозрачность"),
            ]),
            ("📦 Компрессор", [
                ("Порог (дБ)", self.compressor_threshold, -60, 0,
                 "-18=стандарт, -6=лёгкий, -30=сильный"),
                ("Ratio", self.compressor_ratio, 1, 20,
                 "2=мягко, 4=вокал, 8=агрессивно"),
            ]),
            ("✨ Эффекты", [
                ("Эксайтер", self.exciter_drive, 1.0, 3.0,
                 "1.0=выкл, 1.5=тепло, 2.5+=драйв"),
                ("Реверб", self.reverb_wet, 0.0, 0.5,
                 "0=сухой, 0.15=комната, 0.3+=зал"),
                ("Комната", self.reverb_room_size, 0.0, 1.0,
                 "0.2=кабинка, 0.5=комната, 0.8+=собор"),
            ]),
            ("🔊 Мастеринг", [
                ("Лимитер (дБ)", self.limiter_threshold, -10, 0,
                 "-0.5=стандарт, -3=громче"),
            ]),
        ]

        for title, sliders in groups:
            gf = ttk.LabelFrame(left, text=f"  {title}  ", padding=8)
            gf.pack(fill=tk.X, pady=4)
            gf.columnconfigure(1, weight=1)
            for lbl, var, lo, hi, tip in sliders:
                self._eq_slider(gf, lbl, var, lo, hi, tip)

        # ── Правая часть — Live Preview ──
        right = ttk.LabelFrame(main, text="  🔊  Live Preview  ", padding=10)
        right.grid(row=0, column=1, sticky="nsew")

        ttk.Label(right, text="Слушайте изменения\nв реальном времени!",
                  style="Sub.TLabel", justify=tk.CENTER).pack(pady=(0, 8))

        self.rteq_file_lbl = ttk.Label(right, text="Файл не загружен",
                                        style="Hint.TLabel", wraplength=180)
        self.rteq_file_lbl.pack(pady=4)

        load_btn = ttk.Button(right, text="📂 Загрузить", width=16,
                              command=self._rteq_load)
        load_btn.pack(pady=4)
        ToolTip(load_btn, "Загрузить файл для прослушивания")

        ttk.Checkbutton(right, text="Авто-обновление",
                        variable=self._rteq_auto).pack(pady=4)

        ttk.Button(right, text="▶ Слушать", width=16,
                   command=self._rteq_play).pack(pady=4)
        ttk.Button(right, text="🔄 Обновить звук", width=16,
                   command=self._rteq_refresh).pack(pady=4)
        ttk.Button(right, text="⏹ Стоп", width=16,
                   command=self._rteq_stop).pack(pady=4)

        self.rteq_status = ttk.Label(right, text="", style="Play.TLabel")
        self.rteq_status.pack(pady=4)

        # Seek
        sf2 = ttk.Frame(right)
        sf2.pack(fill=tk.X, pady=4)
        self._rteq_seek = tk.DoubleVar(value=0)
        self.rteq_t1 = ttk.Label(sf2, text="0:00", style="Val.TLabel", width=5)
        self.rteq_t1.pack(side=tk.LEFT)
        ttk.Scale(sf2, variable=self._rteq_seek, from_=0, to=100,
                  orient=tk.HORIZONTAL, command=self._on_rteq_seek
                  ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
        self.rteq_t2 = ttk.Label(sf2, text="0:00", style="Val.TLabel", width=5)
        self.rteq_t2.pack(side=tk.LEFT)

        ttk.Label(right, text="─" * 20, style="Sub.TLabel").pack(pady=6)
        ttk.Button(right, text="↩ Сбросить всё", width=16,
                   command=self._reset_enhance).pack(pady=4)

        ttk.Label(right, text="💡 Двигайте ползунки —\nзвук обновится\nавтоматически!",
                  style="Hint.TLabel", justify=tk.CENTER).pack(pady=8)

        # Кнопки снизу
        bf = ttk.Frame(c)
        bf.pack(fill=tk.X, pady=12)
        self.enhance_btn = ttk.Button(bf, text="💾  Сохранить с улучшением",
                                      command=self._do_enhance, width=28)
        self.enhance_btn.pack(side=tk.LEFT, padx=4)
        ToolTip(self.enhance_btn, "Применить все настройки и сохранить файл")
        self.enhance_pb = ttk.Progressbar(c, mode="indeterminate")

        self._tick_rteq()

    def _eq_slider(self, parent, label, var, lo, hi, tooltip=""):
        """Полноширинный слайдер с автообновлением."""
        f = ttk.Frame(parent)
        f.pack(fill=tk.X, pady=3)
        f.columnconfigure(1, weight=1)

        lbl = ttk.Label(f, text=label, width=16, anchor=tk.W)
        lbl.grid(row=0, column=0, sticky=tk.W)
        if tooltip:
            ToolTip(lbl, tooltip)

        sl = ttk.Scale(f, variable=var, from_=lo, to=hi, orient=tk.HORIZONTAL,
                       command=lambda v: self._on_eq_change())
        sl.grid(row=0, column=1, sticky=tk.EW, padx=8)
        if tooltip:
            ToolTip(sl, tooltip)

        ttk.Label(f, textvariable=var, width=6,
                  style="Val.TLabel").grid(row=0, column=2)

    def _on_eq_change(self):
        """Debounce 300ms для автообновления."""
        if not self._rteq_auto.get() or not self._rteq_playing:
            return
        if self._rteq_debounce_id:
            self.root.after_cancel(self._rteq_debounce_id)
        self._rteq_debounce_id = self.root.after(300, self._rteq_refresh)

    def _reset_enhance(self):
        for var, val in [(self.eq_bass_gain, 0), (self.eq_mid_gain, 0),
                         (self.eq_high_gain, 0), (self.compressor_threshold, -18),
                         (self.compressor_ratio, 3), (self.exciter_drive, 1.0),
                         (self.reverb_wet, 0), (self.reverb_room_size, 0.3),
                         (self.limiter_threshold, -0.5)]:
            var.set(val)
        self._status("Настройки сброшены", Theme.FG_DIM)

    def _get_eq_settings(self):
        return {
            "eq_bass_gain": self.eq_bass_gain.get(),
            "eq_mid_gain": self.eq_mid_gain.get(),
            "eq_high_gain": self.eq_high_gain.get(),
            "compressor_threshold": self.compressor_threshold.get(),
            "compressor_ratio": self.compressor_ratio.get(),
            "exciter_drive": self.exciter_drive.get(),
            "reverb_wet": self.reverb_wet.get(),
            "reverb_room_size": self.reverb_room_size.get(),
            "limiter_threshold": self.limiter_threshold.get(),
        }

    # ── Realtime EQ controls ──
    def _rteq_load(self):
        auto = self.output_path.get() or self.input_path.get()
        path = auto if auto and os.path.exists(auto) else None
        if not path:
            path = filedialog.askopenfilename(filetypes=[("Audio", "*.mp3 *.wav *.flac")])
        if not path or not os.path.exists(path):
            return
        try:
            self._status("Загрузка…", Theme.ACCENT)
            self._rteq.load(path)
            self.rteq_file_lbl.config(text=f"✓ {os.path.basename(path)}")
            self._ui(self.rteq_t2.config, text=self._fmt(self._rteq.duration))
            self._status(f"Загружен: {os.path.basename(path)}", Theme.SUCCESS)
        except Exception as e:
            self._status(f"Ошибка: {e}", Theme.DANGER)

    def _rteq_play(self):
        if not self._rteq.loaded:
            self._rteq_load()
            if not self._rteq.loaded:
                return
        self._rteq_stop()
        threading.Thread(target=self._rteq_render_play, daemon=True).start()

    def _rteq_refresh(self):
        """Перерендер с текущей позицией."""
        if not self._rteq.loaded:
            self._rteq_load()
            if not self._rteq.loaded:
                return
        saved_pos = self._rteq_position
        self._rteq_stop()
        threading.Thread(target=self._rteq_render_play, args=(saved_pos,), daemon=True).start()

    def _rteq_render_play(self, start_pos=0.0):
        try:
            self._ui(self.rteq_status.config, text="⏳ Рендер…")
            path = self._rteq.render(self._get_eq_settings())
            if not path:
                return

            self._rteq_playing = True
            self._rteq_play_id += 1
            my_id = self._rteq_play_id
            self._rteq_offset = start_pos
            self._rteq_start = _time.time()

            self._ui(self.rteq_status.config, text="▶ Играет")
            self._status("Превью воспроизводится", Theme.SUCCESS)

            if PLAYER == "pygame":
                pygame.mixer.music.load(path)
                pygame.mixer.music.play()
                if start_pos > 0.5:
                    try:
                        pygame.mixer.music.set_pos(start_pos)
                    except Exception:
                        pass
                while (pygame.mixer.music.get_busy()
                       and self._rteq_playing
                       and self._rteq_play_id == my_id):
                    _time.sleep(0.05)
                if self._rteq_play_id == my_id:
                    pygame.mixer.music.stop()
        except Exception as e:
            self._status(f"Ошибка: {e}", Theme.DANGER)
        finally:
            if self._rteq_play_id == my_id:
                self._rteq_playing = False
                self._ui(self.rteq_status.config, text="")

    def _rteq_stop(self):
        self._rteq_playing = False
        if PLAYER == "pygame":
            try:
                pygame.mixer.music.stop()
            except Exception:
                pass
        self._ui(self.rteq_status.config, text="")

    def _tick_rteq(self):
        if self._rteq_playing and PLAYER == "pygame":
            try:
                pos = self._rteq_offset + (_time.time() - self._rteq_start)
                dur = self._rteq.duration
                if 0 <= pos <= dur and dur > 0:
                    self._rteq_position = pos
                    self._rteq_seek.set(min(pos / dur * 100, 100))
                    self.rteq_t1.config(text=self._fmt(pos))
            except Exception:
                pass
        self.root.after(200, self._tick_rteq)

    def _on_rteq_seek(self, val):
        if self._rteq_playing and PLAYER == "pygame":
            try:
                target = self._rteq.duration * float(val) / 100
                self._rteq_offset = target
                self._rteq_start = _time.time()
                pygame.mixer.music.set_pos(target)
                self.rteq_t1.config(text=self._fmt(target))
            except Exception:
                pass

    # ═══════════════════════════════════════════
    #  TAB 3 — ПЛЕЕР A/B
    # ═══════════════════════════════════════════
    def _tab_player(self):
        c = ttk.Frame(self.player_frame, padding=16)
        c.pack(fill=tk.BOTH, expand=True)

        ttk.Label(c, text="Плеер и сравнение A/B",
                  style="Header.TLabel").pack(anchor=tk.W)
        ttk.Label(c, text="A/B сохраняет позицию — слышите разницу мгновенно",
                  style="Sub.TLabel").pack(anchor=tk.W, pady=(0, 10))

        # Файлы
        ff = ttk.LabelFrame(c, text="  📁  Файлы для сравнения  ", padding=10)
        ff.pack(fill=tk.X, pady=6)
        ff.columnconfigure(1, weight=1)
        self.player_orig_var = tk.StringVar()
        self.player_proc_var = tk.StringVar()

        for r, (lbl, var, auto_fn, tip) in enumerate([
            ("Оригинал:", self.player_orig_var,
             lambda: self.player_orig_var.set(self.input_path.get()),
             "Исходный необработанный файл"),
            ("Обработка:", self.player_proc_var,
             lambda: self.player_proc_var.set(self.output_path.get()),
             "Файл после обработки"),
        ]):
            l = ttk.Label(ff, text=lbl, width=11)
            l.grid(row=r, column=0, sticky=tk.W, pady=5)
            ToolTip(l, tip)
            ttk.Entry(ff, textvariable=var).grid(row=r, column=1, padx=6, sticky=tk.EW)
            ttk.Button(ff, text="…", width=3,
                       command=lambda v=var: self._browse(v)).grid(row=r, column=2)
            ttk.Button(ff, text="← авто", width=7,
                       command=auto_fn).grid(row=r, column=3, padx=4)

        # Управление
        ctrl = ttk.Frame(c)
        ctrl.pack(fill=tk.X, pady=10)
        for txt, cmd, tip in [
            ("▶ Оригинал", self._play_orig, "Воспроизвести оригинал с начала"),
            ("▶ Обработка", self._play_proc, "Воспроизвести обработанный с начала"),
            ("⏹ Стоп", self._stop, "Остановить и сбросить позицию"),
        ]:
            btn = ttk.Button(ctrl, text=txt, command=cmd, width=14)
            btn.pack(side=tk.LEFT, padx=4)
            ToolTip(btn, tip)

        self.ab_btn = ttk.Button(ctrl, text="🔁 A/B: Оригинал",
                                 command=self._toggle_ab, width=20)
        self.ab_btn.pack(side=tk.LEFT, padx=16)
        ToolTip(self.ab_btn, "Мгновенное переключение\nпозиция сохраняется!")

        self.play_lbl = ttk.Label(ctrl, text="", style="Play.TLabel")
        self.play_lbl.pack(side=tk.LEFT, padx=8)

        if PLAYER is None:
            ttk.Label(c, text="⚠ pip install pygame-ce",
                      foreground=Theme.DANGER).pack()

        # Seek
        sf2 = ttk.LabelFrame(c, text="  ⏱  Позиция  ", padding=6)
        sf2.pack(fill=tk.X, pady=6)
        sf2.columnconfigure(1, weight=1)
        self.t_left = ttk.Label(sf2, text="0:00", width=6, style="Val.TLabel")
        self.t_left.grid(row=0, column=0, padx=4)
        self.seek_sl = ttk.Scale(sf2, variable=self._seek_var, from_=0, to=100,
                                 orient=tk.HORIZONTAL, command=self._on_seek)
        self.seek_sl.grid(row=0, column=1, sticky=tk.EW, padx=6)
        self.t_right = ttk.Label(sf2, text="0:00", width=6, style="Val.TLabel")
        self.t_right.grid(row=0, column=2, padx=4)

        # Анализ
        ttk.Button(c, text="📊  Анализировать разницу",
                   command=self._run_analysis).pack(pady=10)

        if not HAS_MPL:
            ttk.Label(c, text="⚠ pip install matplotlib",
                      foreground=Theme.DANGER).pack()

        # Оценки
        score_f = ttk.LabelFrame(c, text="  📈  Оценка изменений  ", padding=10)
        score_f.pack(fill=tk.X, pady=6)
        self.score_labels = {}
        for i, (key, name, tip) in enumerate([
            ("brightness", "ВЧ яркость", "Энергия выше 5 кГц"),
            ("body", "СЧ тело", "Энергия 250-5000 Гц"),
            ("bass", "НЧ бас", "Энергия 40-250 Гц"),
            ("loudness", "Громкость", "Изменение RMS"),
            ("dynamics", "Динамика", "Изменение динамического диапазона"),
        ]):
            cell = ttk.Frame(score_f)
            cell.grid(row=i // 3, column=i % 3, padx=12, pady=4, sticky=tk.W)
            l = ttk.Label(cell, text=name + ":", width=14)
            l.pack(side=tk.LEFT)
            ToolTip(l, tip)
            lbl = ttk.Label(cell, text="—", width=22)
            lbl.pack(side=tk.LEFT)
            self.score_labels[key] = lbl

        # Графики
        self.vis_frame = ttk.Frame(c)
        self.vis_frame.pack(fill=tk.BOTH, expand=True, pady=6)
        if HAS_MPL:
            self._init_plot()

        self._tick_seek()

    def _init_plot(self):
        for w in self.vis_frame.winfo_children():
            w.destroy()
        self.fig = Figure(figsize=(10, 3.4), dpi=90, facecolor=Theme.BG)
        self.ax_w = self.fig.add_subplot(121)
        self.ax_s = self.fig.add_subplot(122)
        for ax, t in [(self.ax_w, "Волна"), (self.ax_s, "Спектр")]:
            ax.set_title(t, fontsize=10, color=Theme.FG)
            ax.set_facecolor(Theme.BG2)
            ax.tick_params(colors=Theme.FG_DIM, labelsize=7)
            ax.grid(True, alpha=0.15, color=Theme.FG_DIM)
            for sp in ax.spines.values():
                sp.set_color(Theme.BORDER)
        self.fig.tight_layout(pad=2)
        cv = FigureCanvasTkAgg(self.fig, master=self.vis_frame)
        cv.draw()
        cv.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self._canvas = cv

    # ═══════════════════════════════════════════
    #  TAB 4 — AI СТЕМЫ
    # ═══════════════════════════════════════════
    def _tab_ai(self):
        c = ttk.Frame(self.ai_frame, padding=16)
        c.pack(fill=tk.BOTH, expand=True)
        try:
            import torch
            has_cuda = torch.cuda.is_available()
            dev_text = f"рџ–Ґ GPU: {'вњ“ ' + torch.cuda.get_device_name(0) if has_cuda else 'вњ— CPU (РјРµРґР»РµРЅРЅРµРµ РІ 5-10x)'}"
            dev_color = Theme.SUCCESS if has_cuda else Theme.WARN
        except Exception:
            dev_text = "вљ  torch РЅРµ РЅР°Р№РґРµРЅ"
            dev_color = Theme.DANGER

        ttk.Label(c, text="Разделение на стемы (Demucs)",
                  style="Header.TLabel").pack(anchor=tk.W)
        ttk.Label(c, text="Python API — FFmpeg НЕ требуется, кириллица OK",
                  foreground=Theme.SUCCESS,
                  font=('Segoe UI', 9, 'bold')).pack(anchor=tk.W, pady=(2, 8))

        # Файлы
        ff = ttk.LabelFrame(c, text="  📁  Файлы  ", padding=10)
        ff.pack(fill=tk.X, pady=6)
        ff.columnconfigure(1, weight=1)

        ttk.Label(ff, text="Файл:", width=8).grid(row=0, column=0, sticky=tk.W, pady=5)
        ttk.Entry(ff, textvariable=self.ai_input_path).grid(row=0, column=1, padx=6, sticky=tk.EW)
        ttk.Button(ff, text="…", width=4,
                   command=lambda: self._browse(self.ai_input_path)).grid(row=0, column=2)

        ttk.Label(ff, text="Папка:", width=8).grid(row=1, column=0, sticky=tk.W, pady=5)
        ttk.Entry(ff, textvariable=self.ai_output_folder).grid(row=1, column=1, padx=6, sticky=tk.EW)
        ttk.Button(ff, text="…", width=4,
                   command=lambda: self.ai_output_folder.set(
                       filedialog.askdirectory() or self.ai_output_folder.get())
                   ).grid(row=1, column=2)

        # Модель
        mf = ttk.LabelFrame(c, text="  🤖  Модель  ", padding=10)
        mf.pack(fill=tk.X, pady=6)
        for val, desc, tip in [
            ("htdemucs", "Быстрая, хорошее качество",
             "4 стема: vocals, drums, bass, other"),
            ("htdemucs_ft", "Медленнее, лучше вокал",
             "Fine-tuned, лучше выделяет вокал"),
            ("htdemucs_6s", "6 стемов (+гитара, пиано)",
             "vocals, drums, bass, guitar, piano, other"),
        ]:
            rb = ttk.Radiobutton(mf, text=f"{val} — {desc}",
                                 variable=self.ai_model_var, value=val)
            rb.pack(anchor=tk.W, pady=2)
            ToolTip(rb, tip)

        # Кнопка
        self.ai_btn = ttk.Button(c, text="🤖  Разделить трек",
                                 command=self._do_ai, width=20)
        self.ai_btn.pack(pady=10)
        ToolTip(self.ai_btn, "CPU: 5-15 мин, GPU: 1-3 мин")
        self.ai_pb = ttk.Progressbar(c, mode="indeterminate")
        ttk.Label(c, text=dev_text, foreground=dev_color,
                  font=('Segoe UI', 9)).pack(anchor=tk.W, pady=(0, 8))

        # Лог
        log_f = ttk.LabelFrame(c, text="  📋  Лог  ", padding=8)
        log_f.pack(fill=tk.BOTH, expand=True, pady=6)
        log_bar = ttk.Frame(log_f)
        log_bar.pack(fill=tk.X, pady=(0, 4))
        ttk.Button(log_bar, text="📋 Копировать",
                   command=self._copy_log, width=14).pack(side=tk.RIGHT)
        ttk.Button(log_bar, text="🗑 Очистить",
                   command=self._clear_log, width=12).pack(side=tk.RIGHT, padx=4)

        self.ai_log = scrolledtext.ScrolledText(
            log_f, height=10, wrap=tk.WORD, font=("Consolas", 9),
            bg=Theme.BG2, fg=Theme.FG, insertbackground=Theme.FG,
            selectbackground=Theme.ACCENT, relief='flat', borderwidth=0)
        self.ai_log.pack(fill=tk.BOTH, expand=True)

        # Контекстное меню
        menu = tk.Menu(self.ai_log, tearoff=0, bg=Theme.CARD, fg=Theme.FG,
                       activebackground=Theme.ACCENT)
        menu.add_command(label="Копировать всё", command=self._copy_log)
        menu.add_command(label="Выделить всё",
                         command=lambda: self.ai_log.tag_add("sel", "1.0", tk.END))
        self.ai_log.bind("<Button-3>", lambda e: menu.tk_popup(e.x_root, e.y_root))
        self.ai_log.bind("<Key>", self._log_key_filter)
        self.ai_log.bind("<Control-Shift-C>", lambda e: (self._copy_sel(), "break"))

    def _log_key_filter(self, e):
        if e.state & 0x4 and e.keysym.lower() in ('c', 'a'):
            return
        if e.keysym in ('Left', 'Right', 'Up', 'Down', 'Home', 'End', 'Prior', 'Next'):
            return
        return "break"

    def _log_key(self, e):
        return self._log_key_filter(e)

    def _log(self, msg):
        self.ai_log.insert(tk.END, msg + "\n")
        self.ai_log.see(tk.END)

    def _clear_log(self):
        self.ai_log.delete("1.0", tk.END)

    def _copy_log(self):
        txt = self.ai_log.get("1.0", tk.END).strip()
        if txt:
            self.root.clipboard_clear()
            self.root.clipboard_append(txt)
            self._status("Лог скопирован ✓", Theme.SUCCESS)

    # ═══════════════════════════════════════════
    #  TAB 5 — СВЕДЕНИЕ СТЕМОВ
    # ═══════════════════════════════════════════
    def _copy_sel(self):
        try:
            txt = self.ai_log.get(tk.SEL_FIRST, tk.SEL_LAST)
            self.root.clipboard_clear()
            self.root.clipboard_append(txt)
        except tk.TclError:
            pass

    def _tab_mix(self):
        c = ttk.Frame(self.mix_frame, padding=16)
        c.pack(fill=tk.BOTH, expand=True)

        ttk.Label(c, text="Сведение стемов",
                  style="Header.TLabel").pack(anchor=tk.W)
        ttk.Label(c, text="Настройте громкость каждого стема и сведите",
                  style="Sub.TLabel").pack(anchor=tk.W, pady=(0, 8))

        ttk.Button(c, text="📂  Загрузить стемы из AI",
                   command=self._auto_load_stems, width=30).pack(anchor=tk.W, pady=4)

        # Стемы
        sf = ttk.LabelFrame(c, text="  🎚  Стемы и громкость  ", padding=12)
        sf.pack(fill=tk.X, pady=6)
        sf.columnconfigure(2, weight=1)

        stem_info = [
            ('vocals', '🎤 Вокал', 'Вокальная дорожка'),
            ('drums', '🥁 Ударные', 'Барабаны и перкуссия'),
            ('bass', '🎸 Бас', 'Бас. Если тихо — увеличьте до 1.5-2.0'),
            ('other', '🎹 Остальное', 'Гитары, синтезаторы, пэды'),
        ]

        for i, (key, label, tip) in enumerate(stem_info):
            lbl = ttk.Label(sf, text=label, width=14)
            lbl.grid(row=i, column=0, sticky=tk.W, pady=6)
            ToolTip(lbl, tip)

            ttk.Button(sf, text="…", width=3,
                       command=lambda k=key: self._browse(self.stem_paths[k])
                       ).grid(row=i, column=1, padx=4)

            ttk.Entry(sf, textvariable=self.stem_paths[key]
                      ).grid(row=i, column=2, sticky=tk.EW, padx=4)

            vol_f = ttk.Frame(sf)
            vol_f.grid(row=i, column=3, padx=8)
            vol_sl = ttk.Scale(vol_f, variable=self.stem_volumes[key],
                               from_=0.0, to=3.0, orient=tk.HORIZONTAL, length=120)
            vol_sl.pack(side=tk.LEFT)
            ToolTip(vol_sl, f"Громкость {label}\n1.0=оригинал, 0=мьют, 2=удвоить")
            ttk.Label(vol_f, textvariable=self.stem_volumes[key],
                      width=5, style="Val.TLabel").pack(side=tk.LEFT, padx=4)

            ttk.Button(sf, text="S", width=3,
                       command=lambda k=key: self._solo_stem(k)).grid(row=i, column=4, padx=2)
            ttk.Button(sf, text="M", width=3,
                       command=lambda k=key: self._mute_stem(k)).grid(row=i, column=5, padx=2)

        # Пресеты
        pf = ttk.LabelFrame(c, text="  🎯  Пресеты  ", padding=10)
        pf.pack(fill=tk.X, pady=6)

        presets = [
            ("Оригинальный", {'vocals': 1, 'drums': 1, 'bass': 1, 'other': 1}),
            ("Усиленный бас", {'vocals': 1, 'drums': 1, 'bass': 1.8, 'other': 1}),
            ("Караоке", {'vocals': 0, 'drums': 1, 'bass': 1, 'other': 1}),
            ("Акцент вокал", {'vocals': 1.3, 'drums': 0.8, 'bass': 0.9, 'other': 0.7}),
            ("Мощный микс", {'vocals': 1.1, 'drums': 1.2, 'bass': 1.5, 'other': 0.9}),
            ("Только вокал", {'vocals': 1, 'drums': 0, 'bass': 0, 'other': 0}),
        ]
        for i, (name, vols) in enumerate(presets):
            ttk.Button(pf, text=name, width=16,
                       command=lambda v=vols: self._apply_mix_preset(v)
                       ).grid(row=i // 3, column=i % 3, padx=4, pady=3)

        # Выход
        of = ttk.LabelFrame(c, text="  💾  Результат  ", padding=10)
        of.pack(fill=tk.X, pady=6)
        of.columnconfigure(1, weight=1)
        ttk.Label(of, text="Файл:", width=8).grid(row=0, column=0, sticky=tk.W)
        ttk.Entry(of, textvariable=self.mix_output_path).grid(row=0, column=1, padx=6, sticky=tk.EW)
        ttk.Button(of, text="…", width=4,
                   command=lambda: self.mix_output_path.set(
                       filedialog.asksaveasfilename(defaultextension=".wav",
                                                    filetypes=[("WAV", "*.wav")]
                                                    ) or self.mix_output_path.get())
                   ).grid(row=0, column=2)

        # Кнопки
        bf = ttk.Frame(c)
        bf.pack(fill=tk.X, pady=12)
        ttk.Button(bf, text="▶ Прослушать", width=16,
                   command=self._preview_mix).pack(side=tk.LEFT, padx=4)
        ttk.Button(bf, text="⏹ Стоп", width=10,
                   command=self._stop_mix).pack(side=tk.LEFT, padx=4)
        ttk.Button(bf, text="💾 Сохранить", width=16,
                   command=self._save_mix).pack(side=tk.LEFT, padx=16)
        self.mix_lbl = ttk.Label(bf, text="", style="Play.TLabel")
        self.mix_lbl.pack(side=tk.LEFT, padx=8)
        self.mix_pb = ttk.Progressbar(c, mode="indeterminate")

        ttk.Label(c, text="💡 Бас тихий из Suno? Громкость 1.5-2.0 или пресет «Мощный»",
                  style="Hint.TLabel").pack(anchor=tk.W, pady=8)

    # ═══════════════════════════════════════════
    #  TAB 6 — АНАЛИЗ
    # ═══════════════════════════════════════════
    def _tab_analyze(self):
        c = ttk.Frame(self.analyze_frame, padding=16)
        c.pack(fill=tk.BOTH, expand=True)

        ttk.Label(c, text="Умный анализ трека",
                  style="Header.TLabel").pack(anchor=tk.W)
        ttk.Label(c, text="Определяет характер звучания, находит проблемы, предлагает настройки",
                  style="Sub.TLabel").pack(anchor=tk.W, pady=(0, 10))

        ff = ttk.LabelFrame(c, text="  📁  Файл для анализа  ", padding=10)
        ff.pack(fill=tk.X, pady=6)
        ff.columnconfigure(1, weight=1)
        ttk.Label(ff, text="Файл:", width=8).grid(row=0, column=0, sticky=tk.W)
        ttk.Entry(ff, textvariable=self.analyze_path).grid(row=0, column=1, padx=6, sticky=tk.EW)
        ttk.Button(ff, text="…", width=4,
                   command=lambda: self._browse(self.analyze_path)).grid(row=0, column=2)
        ttk.Button(ff, text="← Из восст.", width=12,
                   command=lambda: self.analyze_path.set(self.input_path.get())
                   ).grid(row=0, column=3, padx=4)

        bf = ttk.Frame(c)
        bf.pack(pady=8)
        self.analyze_btn = ttk.Button(bf, text="🔍 Анализировать",
                                      command=self._do_analyze, width=25)
        self.analyze_btn.pack(side=tk.LEFT, padx=4)
        ToolTip(self.analyze_btn, "Полный анализ: спектр, громкость,\nстерео, проблемы, рекомендации")

        self.apply_suggest_btn = ttk.Button(bf, text="✨ Применить рекомендации",
                                            command=self._apply_suggestions,
                                            width=25, state=tk.DISABLED)
        self.apply_suggest_btn.pack(side=tk.LEFT, padx=4)
        ToolTip(self.apply_suggest_btn, "Установить рекомендуемые значения\nна вкладке «Улучшение»")

        self.analyze_pb = ttk.Progressbar(c, mode="indeterminate")

        self.analysis_text = scrolledtext.ScrolledText(
            c, height=28, wrap=tk.WORD, font=("Consolas", 10),
            bg=Theme.BG2, fg=Theme.FG, insertbackground=Theme.FG,
            selectbackground=Theme.ACCENT, relief='flat')
        self.analysis_text.pack(fill=tk.BOTH, expand=True, pady=8)
        self.analysis_text.bind("<Key>", self._log_key_filter)

    # ═══════════════════════════════════════════
    #  TAB 7 — АНТИДЕТЕКТ
    # ═══════════════════════════════════════════
    def _tab_antidetect(self):
        c = ttk.Frame(self.ad_frame, padding=16)
        c.pack(fill=tk.BOTH, expand=True)

        ttk.Label(c, text="Маскировка AI-происхождения",
                  style="Header.TLabel").pack(anchor=tk.W)
        ttk.Label(c, text="Имитирует характеристики реальной записи для обхода AI-детекторов",
                  style="Sub.TLabel").pack(anchor=tk.W, pady=(0, 10))

        # Файлы
        ff = ttk.LabelFrame(c, text="  📁  Файлы  ", padding=10)
        ff.pack(fill=tk.X, pady=6)
        ff.columnconfigure(1, weight=1)

        for r, (lbl, var) in enumerate([("Вход:", self.ad_input), ("Выход:", self.ad_output)]):
            ttk.Label(ff, text=lbl, width=8).grid(row=r, column=0, sticky=tk.W, pady=5)
            ttk.Entry(ff, textvariable=var).grid(row=r, column=1, padx=6, sticky=tk.EW)
            if r == 0:
                ttk.Button(ff, text="…", width=4,
                           command=lambda: self._browse(self.ad_input)).grid(row=r, column=2)
                ttk.Button(ff, text="← авто", width=7,
                           command=lambda: self.ad_input.set(
                               self.output_path.get() or self.input_path.get())
                           ).grid(row=r, column=3, padx=4)
            else:
                ttk.Button(ff, text="…", width=4,
                           command=lambda: self.ad_output.set(
                               filedialog.asksaveasfilename(
                                   defaultextension=".wav",
                                   filetypes=[("WAV", "*.wav")]
                               ) or self.ad_output.get())
                           ).grid(row=r, column=2)

        # Методы
        main = ttk.Frame(c)
        main.pack(fill=tk.BOTH, expand=True, pady=6)
        main.columnconfigure(0, weight=1)
        main.columnconfigure(1, weight=1)

        # Левая колонка
        left = ttk.Frame(main)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 6))

        g1 = ttk.LabelFrame(left, text="  🧹 Метаданные  ", padding=8)
        g1.pack(fill=tk.X, pady=4)
        cb1 = ttk.Checkbutton(g1, text="Удалить ВСЕ метаданные", variable=self.ad_strip_meta)
        cb1.pack(anchor=tk.W)
        ToolTip(cb1, "Suno записывает свои метки в файл!\nЭтот пункт их полностью удаляет.")

        g2 = ttk.LabelFrame(left, text="  🔄 Спектральная маскировка  ", padding=8)
        g2.pack(fill=tk.X, pady=4)

        cb2 = ttk.Checkbutton(g2, text="Ресемплинг (ломает отпечаток)", variable=self.ad_resample)
        cb2.pack(anchor=tk.W)
        ToolTip(cb2, "44100→48000→44100\nРазмывает спектральный паттерн генератора")

        cb3 = ttk.Checkbutton(g2, text="Микро-питч (±центов, незаметно)", variable=self.ad_micro_pitch)
        cb3.pack(anchor=tk.W, pady=(4, 0))
        ToolTip(cb3, "Сдвигает высоту на ±5 центов.\nНе слышно, но меняет спектр каждой ноты")

        pf2 = ttk.Frame(g2)
        pf2.pack(fill=tk.X, pady=2)
        ttk.Label(pf2, text="  Центы:").pack(side=tk.LEFT)
        ttk.Scale(pf2, variable=self.ad_pitch_cents, from_=1, to=15,
                  orient=tk.HORIZONTAL, length=100).pack(side=tk.LEFT, padx=4)
        ttk.Label(pf2, textvariable=self.ad_pitch_cents, width=4,
                  style="Val.TLabel").pack(side=tk.LEFT)

        cb4 = ttk.Checkbutton(g2, text="Микро-темп (0.2%)", variable=self.ad_micro_tempo)
        cb4.pack(anchor=tk.W, pady=(4, 0))
        ToolTip(cb4, "Меняет темп на 0.2%.\nНе слышно, меняет временнýю структуру.")

        # Правая колонка
        right = ttk.Frame(main)
        right.grid(row=0, column=1, sticky="nsew", padx=(6, 0))

        g3 = ttk.LabelFrame(right, text="  🎛 Аналоговая эмуляция  ", padding=8)
        g3.pack(fill=tk.X, pady=4)

        cb5 = ttk.Checkbutton(g3, text="Аналоговый характер (тёплое насыщение)", variable=self.ad_analog)
        cb5.pack(anchor=tk.W)
        ToolTip(cb5, "Имитация лампового преампа.\nAI слишком «чистый» — это его выдаёт!")

        wf = ttk.Frame(g3)
        wf.pack(fill=tk.X, pady=2)
        ttk.Label(wf, text="  Теплота:").pack(side=tk.LEFT)
        ttk.Scale(wf, variable=self.ad_warmth, from_=0.1, to=0.8,
                  orient=tk.HORIZONTAL, length=100).pack(side=tk.LEFT, padx=4)
        ttk.Label(wf, textvariable=self.ad_warmth, width=4,
                  style="Val.TLabel").pack(side=tk.LEFT)

        cb6 = ttk.Checkbutton(g3, text="Room tone (шум помещения)", variable=self.ad_room)
        cb6.pack(anchor=tk.W, pady=(4, 0))
        ToolTip(cb6, "Реальные записи ВСЕГДА имеют room tone.\nAI — мертвенно тихий в паузах.")

        rf = ttk.Frame(g3)
        rf.pack(fill=tk.X, pady=2)
        ttk.Label(rf, text="  Уровень (дБ):").pack(side=tk.LEFT)
        ttk.Scale(rf, variable=self.ad_room_level, from_=-70, to=-40,
                  orient=tk.HORIZONTAL, length=100).pack(side=tk.LEFT, padx=4)
        ttk.Label(rf, textvariable=self.ad_room_level, width=5,
                  style="Val.TLabel").pack(side=tk.LEFT)

        g4 = ttk.LabelFrame(right, text="  🔊 Финализация  ", padding=8)
        g4.pack(fill=tk.X, pady=4)

        cb7 = ttk.Checkbutton(g4, text="Стерео гуманизация", variable=self.ad_stereo)
        cb7.pack(anchor=tk.W)
        ToolTip(cb7, "AI делает идеальное стерео.\nДобавляет микро-различие L/R.")

        cb8 = ttk.Checkbutton(g4, text="Виниловая текстура (тонкая)", variable=self.ad_vinyl)
        cb8.pack(anchor=tk.W, pady=(4, 0))
        ToolTip(cb8, "Wow/flutter + редкие щелчки.\nОпционально, для максимальной маскировки.")

        cb9 = ttk.Checkbutton(g4, text="TPDF дитеринг", variable=self.ad_dither)
        cb9.pack(anchor=tk.W, pady=(4, 0))
        ToolTip(cb9, "Профессиональный дитеринг.\nЗаменяет цифровую «тишину».")

        # Пресеты
        prf = ttk.LabelFrame(c, text="  🎯  Пресеты  ", padding=8)
        prf.pack(fill=tk.X, pady=6)

        ad_presets = [
            ("Минимальный", "Метаданные + дитер",
             {'strip_metadata': True, 'resample': False, 'micro_pitch': False,
              'micro_tempo': False, 'analog': False, 'room_tone': False,
              'stereo_humanize': False, 'vinyl': False, 'dither': True}),
            ("Стандартный (рекоменд.)", "Щадящая маскировка",
             {'strip_metadata': True, 'resample': True, 'micro_pitch': True,
              'micro_tempo': False, 'analog': True, 'room_tone': True,
              'stereo_humanize': True, 'vinyl': False, 'dither': True}),
            ("Максимальный", "Все техники (мягко)",
             {'strip_metadata': True, 'resample': True, 'micro_pitch': True,
              'micro_tempo': True, 'analog': True, 'room_tone': True,
              'stereo_humanize': True, 'vinyl': True, 'dither': True}),
        ]
        
        for i, (name, desc, preset) in enumerate(ad_presets):
            btn = ttk.Button(prf, text=name, width=25,
                             command=lambda p=preset: self._apply_ad_preset(p))
            btn.grid(row=0, column=i, padx=6, pady=4)
            ToolTip(btn, desc)

        # Кнопки
        bf = ttk.Frame(c)
        bf.pack(fill=tk.X, pady=8)
        self.ad_btn = ttk.Button(bf, text="🔒  Обработать",
                                 command=self._do_antidetect, width=25)
        self.ad_btn.pack(side=tk.LEFT, padx=4)
        ToolTip(self.ad_btn, "Применить все выбранные техники")
        self.ad_status = ttk.Label(bf, text="", style="Play.TLabel")
        self.ad_status.pack(side=tk.LEFT, padx=8)
        self.ad_pb = ttk.Progressbar(c, mode="indeterminate")

        # Лог
        self.ad_log = scrolledtext.ScrolledText(
            c, height=6, wrap=tk.WORD, font=("Consolas", 9),
            bg=Theme.BG2, fg=Theme.FG, relief='flat')
        self.ad_log.pack(fill=tk.BOTH, expand=True, pady=6)
        self.ad_log.bind("<Key>", self._log_key_filter)

        ttk.Label(c, text="💡 Порядок: Восстановление → Улучшение → Анти-детект (последним!)",
                  style="Hint.TLabel").pack(anchor=tk.W)

    def _apply_ad_preset(self, preset):
        mapping = {
            'strip_metadata': self.ad_strip_meta,
            'resample': self.ad_resample,
            'micro_pitch': self.ad_micro_pitch,
            'micro_tempo': self.ad_micro_tempo,
            'analog': self.ad_analog,
            'room_tone': self.ad_room,
            'stereo_humanize': self.ad_stereo,
            'vinyl': self.ad_vinyl,
            'dither': self.ad_dither,
        }
        for key, var in mapping.items():
            var.set(preset.get(key, False))

    # ═══════════════════════════════════════════
    #  ПЛЕЕР A/B
    # ═══════════════════════════════════════════
    def _play(self, path, pos=0.0, label=""):
        self._stop_internal()
        self._play_id += 1
        my_id = self._play_id
        self._ui(self.play_lbl.config, text=label)
        threading.Thread(target=self._play_thread, args=(path, pos, my_id), daemon=True).start()

    def _play_thread(self, path, pos, my_id):
        self._playing = True
        self._play_offset = pos
        self._play_start_time = _time.time()
        try:
            if PLAYER == "pygame":
                pygame.mixer.music.load(path)
                self._duration = self._get_dur(path)
                self._ui(self.t_right.config, text=self._fmt(self._duration))
                pygame.mixer.music.play()
                if pos > 0.5:
                    try:
                        pygame.mixer.music.set_pos(pos)
                    except Exception:
                        pass
                while (pygame.mixer.music.get_busy()
                       and self._playing
                       and self._play_id == my_id):
                    _time.sleep(0.05)
                if self._play_id == my_id:
                    pygame.mixer.music.stop()
            else:
                if os.name == 'nt':
                    os.startfile(path)
                else:
                    subprocess.Popen(["xdg-open", path])
        except Exception as e:
            self._status(f"Ошибка плеера: {e}", Theme.DANGER)
        finally:
            if self._play_id == my_id:
                self._playing = False
                self._ui(self.play_lbl.config, text="")

    def _get_dur(self, path):
        try:
            return get_audio_duration(path)
        except Exception:
            return 0.0

    def _tick_seek(self):
        if self._playing and PLAYER == "pygame" and not self._seek_updating:
            try:
                pos = self._play_offset + (_time.time() - self._play_start_time)
                if 0 <= pos <= self._duration:
                    self._last_position = pos
                    pct = pos / max(self._duration, 0.1) * 100
                    self._seek_var.set(min(pct, 100))
                    self.t_left.config(text=self._fmt(pos))
            except Exception:
                pass
        self.root.after(200, self._tick_seek)

    def _on_seek(self, val):
        if self._playing and PLAYER == "pygame" and self._duration > 0:
            self._seek_updating = True
            try:
                target = self._duration * float(val) / 100
                self._last_position = target
                self._play_offset = target
                self._play_start_time = _time.time()
                pygame.mixer.music.set_pos(target)
                self.t_left.config(text=self._fmt(target))
            except Exception:
                pass
            finally:
                self._seek_updating = False

    def _stop_internal(self):
        self._playing = False
        if PLAYER == "pygame":
            try:
                pygame.mixer.music.stop()
            except Exception:
                pass

    def _stop(self):
        self._stop_internal()
        self._last_position = 0.0
        self._ui(self.play_lbl.config, text="")
        self._ui(self._seek_var.set, 0)
        self._ui(self.t_left.config, text="0:00")

    def _play_orig(self):
        p = self.player_orig_var.get()
        if p and os.path.exists(p):
            self._last_position = 0.0
            self._play(p, 0.0, "▶ Оригинал")

    def _play_proc(self):
        p = self.player_proc_var.get()
        if p and os.path.exists(p):
            self._last_position = 0.0
            self._play(p, 0.0, "▶ Обработанный")

    def _toggle_ab(self):
        saved = self._last_position
        self._stop_internal()
        _time.sleep(0.05)

        if self._ab_mode == "original":
            self._ab_mode = "processed"
            self._ui(self.ab_btn.config, text="🔁 A/B: Обработанный")
            p = self.player_proc_var.get()
            if p and os.path.exists(p):
                self._play(p, saved, "▶ Обработанный")
        else:
            self._ab_mode = "original"
            self._ui(self.ab_btn.config, text="🔁 A/B: Оригинал")
            p = self.player_orig_var.get()
            if p and os.path.exists(p):
                self._play(p, saved, "▶ Оригинал")

    # ═══════════════════════════════════════════
    #  АНАЛИЗ (сравнение в плеере)
    # ═══════════════════════════════════════════
    def _run_analysis(self):
        o = self.player_orig_var.get()
        p = self.player_proc_var.get()
        if not (o and p and os.path.exists(o) and os.path.exists(p)):
            messagebox.showwarning("!", "Укажите оба файла")
            return
        if not HAS_MPL:
            messagebox.showinfo("!", "pip install matplotlib")
            return
        self._status("Анализирую…", Theme.ACCENT)
        threading.Thread(target=self._analysis_bg, args=(o, p), daemon=True).start()

    def _analysis_bg(self, orig_path, proc_path):
        try:
            yo, sr = load_audio(orig_path, sr=None, mono=True, duration=60)
            yp, _ = load_audio(proc_path, sr=sr, mono=True, duration=60)
            ml = min(len(yo), len(yp))
            yo, yp = yo[:ml], yp[:ml]
            t = np.linspace(0, ml / sr, ml)

            n_fft = 4096
            freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
            eps = 1e-10
            from scipy.ndimage import uniform_filter1d

            def make_db(y):
                return 20 * np.log10(uniform_filter1d(np.abs(np.fft.rfft(y, n=n_fft)), 25) + eps)

            dbo = make_db(yo)
            dbp = make_db(yp)

            def band(lo, hi):
                m = (freqs >= lo) & (freqs <= hi)
                return (np.mean(dbo[m]), np.mean(dbp[m])) if m.any() else (0, 0)

            self.root.after(0, self._show_comparison,
                            t, yo, yp, freqs, dbo, dbp,
                            band(40, 250), band(250, 5000), band(5000, 20000),
                            np.sqrt(np.mean(yo ** 2)), np.sqrt(np.mean(yp ** 2)),
                            np.std(yo), np.std(yp))
        except Exception as e:
            self._status(f"Ошибка: {e}", Theme.DANGER)

    def _score(self, key, diff, pos_good=True):
        lbl = self.score_labels[key]
        if abs(diff) < 0.5:
            lbl.config(text="○ без изменений", style="TLabel")
        elif (diff > 0) == pos_good:
            lbl.config(text=f"▲ лучше ({diff:+.1f} дБ)", style="Good.TLabel")
        else:
            lbl.config(text=f"▼ хуже ({diff:+.1f} дБ)", style="Bad.TLabel")

    def _show_comparison(self, t, yo, yp, freqs, dbo, dbp,
                         bb, bm, bh, ro, rp, do_, dp):
        eps = 1e-10
        self._score("brightness", bh[1] - bh[0])
        self._score("body", bm[1] - bm[0])
        self._score("bass", bb[1] - bb[0])
        self._score("loudness", 20 * np.log10((rp + eps) / (ro + eps)))
        self._score("dynamics", 20 * np.log10((dp + eps) / (do_ + eps)))

        self.ax_w.cla()
        self.ax_s.cla()

        step = max(1, len(t) // 5000)
        self.ax_w.plot(t[::step], yo[::step], color='#4cc9f0', alpha=.7, lw=.6, label="Ориг")
        self.ax_w.plot(t[::step], yp[::step], color='#f72585', alpha=.7, lw=.6, label="Обр")
        self.ax_w.legend(fontsize=7, facecolor=Theme.CARD, edgecolor=Theme.BORDER, labelcolor=Theme.FG)
        self.ax_w.set_title("Волна", fontsize=10, color=Theme.FG)

        mask = freqs <= 20000
        self.ax_s.plot(freqs[mask], dbo[mask], color='#4cc9f0', lw=1, label="Ориг")
        self.ax_s.plot(freqs[mask], dbp[mask], color='#f72585', lw=1, label="Обр")
        self.ax_s.fill_between(freqs[mask], dbo[mask], dbp[mask],
                                where=dbp[mask] > dbo[mask], color=Theme.SUCCESS, alpha=.3)
        self.ax_s.fill_between(freqs[mask], dbo[mask], dbp[mask],
                                where=dbp[mask] < dbo[mask], color=Theme.DANGER, alpha=.3)
        self.ax_s.legend(fontsize=7, facecolor=Theme.CARD, edgecolor=Theme.BORDER, labelcolor=Theme.FG)
        self.ax_s.set_title("Спектр", fontsize=10, color=Theme.FG)
        self.ax_s.set_xscale("log")
        self.ax_s.set_xlim(20, 20000)

        for ax in (self.ax_w, self.ax_s):
            ax.set_facecolor(Theme.BG2)
            ax.tick_params(colors=Theme.FG_DIM, labelsize=7)
            ax.grid(True, alpha=.12, color=Theme.FG_DIM)
            for sp in ax.spines.values():
                sp.set_color(Theme.BORDER)

        self.fig.tight_layout(pad=2)
        self._canvas.draw()
        self._status("Анализ завершён ✓", Theme.SUCCESS)

    # ═══════════════════════════════════════════
    #  ОБРАБОТКА — потоки
    # ═══════════════════════════════════════════
    def _do_restore(self):
        if not self.input_path.get():
            messagebox.showwarning("!", "Выберите файл")
            return
        if not self._begin_task("restore"):
            return
        if not self.output_path.get():
            self.output_path.set(os.path.splitext(self.input_path.get())[0] + "_restored.wav")
        threading.Thread(target=self._t_restore, daemon=True).start()

    def _t_restore(self):
        inp, out = self.input_path.get(), self.output_path.get()
        settings = {
            "noise_reduction": self.noise_reduction.get(),
            "noise_prop": self.noise_prop.get(),
            "gate_enabled": self.gate_enabled.get(),
            "gate_threshold": self.gate_threshold.get(),
            "gate_ratio": self.gate_ratio.get(),
            "gate_attack": 5.0, "gate_release": 200.0,
            "deesser": self.deesser.get(),
            "eq_bass_gain": 0, "eq_mid_gain": 0, "eq_high_gain": 0,
            "compressor_threshold": 0, "compressor_ratio": 3,
            "exciter_drive": 1.0, "reverb_wet": 0.0,
            "limiter_threshold": -0.5,
        }
        try:
            self._ui(self.restore_btn.config, state=tk.DISABLED)
            self._ui(self._show_pb, self.restore_pb)
            self._status("Восстановление…", Theme.ACCENT)
            AudioRestorer(inp, out).process(settings)
            self._status("Готово ✓", Theme.SUCCESS)
            self._ui(messagebox.showinfo, "Готово", f"Сохранено:\n{out}")
        except Exception as e:
            LOGGER.exception("Restore failed")
            self._status(f"Ошибка: {e}", Theme.DANGER)
            self._ui(messagebox.showerror, "Ошибка", str(e))
        finally:
            self._end_task("restore")
            self._ui(self._hide_pb, self.restore_pb)
            self._ui(self.restore_btn.config, state=tk.NORMAL)

    def _do_enhance(self):
        if not self.input_path.get():
            messagebox.showwarning("!", "Выберите файл на вкладке Восстановление")
            return
        if not self._begin_task("enhance"):
            return
        if not self.output_path.get():
            self.output_path.set(os.path.splitext(self.input_path.get())[0] + "_enhanced.wav")
        threading.Thread(target=self._t_enhance, daemon=True).start()

    def _t_enhance(self):
        inp, out = self.input_path.get(), self.output_path.get()
        settings = {
            "noise_reduction": False, "gate_enabled": False,
            "gate_threshold": -80, "gate_ratio": 2,
            "gate_attack": 5.0, "gate_release": 200.0, "deesser": False,
            **self._get_eq_settings(),
        }
        try:
            self._ui(self.enhance_btn.config, state=tk.DISABLED)
            self._ui(self._show_pb, self.enhance_pb)
            self._status("Улучшение…", Theme.ACCENT)
            AudioRestorer(inp, out).process(settings)
            self._status("Готово ✓", Theme.SUCCESS)
            self._ui(messagebox.showinfo, "Готово", f"Сохранено:\n{out}")
        except Exception as e:
            LOGGER.exception("Enhance failed")
            self._status(f"Ошибка: {e}", Theme.DANGER)
            self._ui(messagebox.showerror, "Ошибка", str(e))
        finally:
            self._end_task("enhance")
            self._ui(self._hide_pb, self.enhance_pb)
            self._ui(self.enhance_btn.config, state=tk.NORMAL)

    def _do_ai(self):
        if not self.ai_input_path.get():
            messagebox.showwarning("!", "Выберите файл")
            return
        if not self._begin_task("ai"):
            return
        threading.Thread(target=self._t_ai, daemon=True).start()

    def _t_ai(self):
        ai_in = self.ai_input_path.get()
        ai_out = self.ai_output_folder.get()
        model = self.ai_model_var.get()
        try:
            self._ui(self.ai_btn.config, state=tk.DISABLED)
            self._ui(self._show_pb, self.ai_pb)
            self._ui(self._clear_log)
            self._ui(self._log, f"═══ Demucs: {model} ═══")
            self._ui(self._log, f"Файл: {ai_in}")
            self._status("AI разделение…", Theme.ACCENT)

            result = AIStemSeparator(ai_in, ai_out).separate(
                model_name=model,
                log_cb=lambda msg: self._ui(self._log, msg))

            self._status("Разделение завершено ✓", Theme.SUCCESS)
            self._ui(messagebox.showinfo, "Готово", f"Файлы:\n{result}")
        except Exception as e:
            err = str(e)
            LOGGER.exception("AI separation failed")
            self._ui(self._log, f"\nОШИБКА:\n{err}")
            self._status("Ошибка AI — см. лог", Theme.DANGER)
        finally:
            self._end_task("ai")
            self._ui(self._hide_pb, self.ai_pb)
            self._ui(self.ai_btn.config, state=tk.NORMAL)

    # ── Mixer ──
    def _auto_load_stems(self):
        ai_in = self.ai_input_path.get()
        if not ai_in:
            messagebox.showwarning("!", "Сначала укажите файл в AI вкладке")
            return
        name = os.path.splitext(os.path.basename(ai_in))[0]
        base = os.path.join(self.ai_output_folder.get(), self.ai_model_var.get(), name)
        found = 0
        for stem in ['vocals', 'drums', 'bass', 'other']:
            path = os.path.join(base, f"{stem}.wav")
            if os.path.exists(path):
                self.stem_paths[stem].set(path)
                found += 1
        if found:
            if not self.mix_output_path.get():
                self.mix_output_path.set(os.path.join(os.path.dirname(ai_in), f"{name}_remixed.wav"))
            self._status(f"Загружено {found} стемов", Theme.SUCCESS)
        else:
            messagebox.showwarning("!", f"Стемы не найдены: {base}")

    def _apply_mix_preset(self, volumes):
        for key, val in volumes.items():
            if key in self.stem_volumes:
                self.stem_volumes[key].set(val)

    def _solo_stem(self, solo_key):
        for key in self.stem_volumes:
            self.stem_volumes[key].set(1.0 if key == solo_key else 0.0)

    def _mute_stem(self, mute_key):
        current = self.stem_volumes[mute_key].get()
        self.stem_volumes[mute_key].set(0.0 if current > 0 else 1.0)

    def _mix_stems(self):
        result = None
        sr = None
        for key in ['vocals', 'drums', 'bass', 'other']:
            path = self.stem_paths[key].get()
            vol = self.stem_volumes[key].get()
            if not path or not os.path.exists(path) or vol == 0:
                continue
            audio, file_sr = load_audio(path, sr=sr, mono=False)
            if sr is None:
                sr = file_sr
            if audio.ndim == 1:
                audio = np.stack([audio, audio])
            audio = audio * vol
            if result is None:
                result = audio
            else:
                min_len = min(result.shape[1], audio.shape[1])
                result = result[:, :min_len] + audio[:, :min_len]
        if result is None:
            raise Exception("Нет загруженных стемов!")
        mx = np.max(np.abs(result))
        if mx > 1.0:
            result = result / mx * 0.95
        return result.T.astype(np.float32), sr

    def _preview_mix(self):
        threading.Thread(target=self._preview_mix_thread, daemon=True).start()

    def _preview_mix_thread(self):
        try:
            self._ui(self.mix_lbl.config, text="⏳ Сведение…")
            audio, sr = self._mix_stems()
            fd, tmp = tempfile.mkstemp(suffix=".wav", prefix="mix_")
            os.close(fd)
            write_audio(tmp, audio, sr, subtype="PCM_16")
            self._ui(self.mix_lbl.config, text="▶ Играет")
            if PLAYER == "pygame":
                pygame.mixer.music.load(tmp)
                pygame.mixer.music.play()
                while pygame.mixer.music.get_busy():
                    _time.sleep(0.05)
                pygame.mixer.music.stop()
            elif os.name == 'nt':
                os.startfile(tmp)
            else:
                subprocess.Popen(["xdg-open", tmp])
            try:
                os.remove(tmp)
            except Exception:
                pass
        except Exception as e:
            self._ui(messagebox.showerror, "Ошибка", str(e))
        finally:
            self._ui(self.mix_lbl.config, text="")

    def _stop_mix(self):
        if PLAYER == "pygame":
            try:
                pygame.mixer.music.stop()
            except Exception:
                pass
        self.mix_lbl.config(text="")

    def _save_mix(self):
        if not self.mix_output_path.get():
            messagebox.showwarning("!", "Укажите выходной файл")
            return
        threading.Thread(target=self._save_mix_thread, daemon=True).start()

    def _save_mix_thread(self):
        try:
            self._ui(self._show_pb, self.mix_pb)
            self._status("Сведение…", Theme.ACCENT)
            audio, sr = self._mix_stems()
            write_audio(self.mix_output_path.get(), audio, sr, subtype="PCM_16")
            self._status("Микс сохранён ✓", Theme.SUCCESS)
            self._ui(messagebox.showinfo, "Готово", f"Сохранено:\n{self.mix_output_path.get()}")
        except Exception as e:
            self._status(f"Ошибка: {e}", Theme.DANGER)
            self._ui(messagebox.showerror, "Ошибка", str(e))
        finally:
            self._ui(self._hide_pb, self.mix_pb)

    # ── Track Analysis ──
    def _do_analyze(self):
        path = self.analyze_path.get()
        if not path or not os.path.exists(path):
            messagebox.showwarning("!", "Выберите файл для анализа")
            return
        if not self._begin_task("analyze"):
            return
        threading.Thread(target=self._t_analyze, args=(path,), daemon=True).start()

    def _t_analyze(self, path):
        try:
            self._ui(self.analyze_btn.config, state=tk.DISABLED)
            self._ui(self._show_pb, self.analyze_pb)
            self._status("Анализирую трек…", Theme.ACCENT)

            results = TrackAnalyzer(path).analyze()
            self._suggested = results.get('suggested_settings')

            self._ui(self._show_analysis_results, results)
            self._status("Анализ завершён ✓", Theme.SUCCESS)
            self._ui(self.apply_suggest_btn.config, state=tk.NORMAL)
        except Exception as e:
            LOGGER.exception("Track analysis failed")
            self._status(f"Ошибка: {e}", Theme.DANGER)
        finally:
            self._end_task("analyze")
            self._ui(self._hide_pb, self.analyze_pb)
            self._ui(self.analyze_btn.config, state=tk.NORMAL)

    def _show_analysis_results(self, r):
        t = self.analysis_text
        t.delete("1.0", tk.END)

        def ft(sec):
            m, s = divmod(int(sec), 60)
            h, m = divmod(m, 60)
            return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"

        lines = [
            f"{'═' * 60}",
            f"  🔍 АНАЛИЗ: {r['filename']}",
            f"{'═' * 60}", "",
            f"📋 ФАЙЛ",
            f"  Формат:      {r['format']} / {r['subtype']}",
            f"  Каналы:      {r['channels']} ({'стерео' if r['channels'] >= 2 else 'моно'})",
            f"  Частота:     {r['sr']} Гц",
            f"  Длительность:{ft(r['duration'])} ({r['duration']:.2f} сек)",
            f"  Размер:      {r['file_size_mb']:.1f} МБ",
            f"  Битрейт:     {r['bitrate_kbps']:.0f} кбит/с", "",
            f"{'─' * 60}",
            f"🔊 ГРОМКОСТЬ",
            f"  Пик:   {r['peak_db']:.1f} дБ  "
            f"{'🔴КЛИП!' if r['peak_db'] >= -0.1 else '🟡опасно' if r['peak_db'] > -1 else '🟢OK'}",
            f"  RMS:   {r['rms_db']:.1f} дБ",
            f"  LUFS≈  {r['lufs_approx']:.1f}",
            f"  ДД:    {r['dynamic_range_db']:.1f} дБ  "
            f"{'🔴сжат' if r['dynamic_range_db'] < 6 else '🟡мало' if r['dynamic_range_db'] < 9 else '🟢OK'}",
            f"  RMS диапазон: {r['loudness_range_db']:.1f} дБ", "",
            f"{'─' * 60}",
            f"📊 СПЕКТРАЛЬНЫЙ БАЛАНС", "",
            f"  {'Полоса':<16} {'Диапазон':<14} {'%':>6} {'дБ':>8}",
            f"  {'─' * 16} {'─' * 14} {'─' * 6} {'─' * 8}",
        ]

        for key, name in [
            ('band_sub_bass', 'Саб-бас'), ('band_bass', 'Бас'),
            ('band_low_mid', 'Низ. серед.'), ('band_mid', 'Середина'),
            ('band_high_mid', 'Верх. серед.'), ('band_high', 'Верхние'),
            ('band_air', 'Воздух'),
        ]:
            b = r[key]
            bar_len = min(25, int(b['pct'] / 2))
            bar = '█' * bar_len + '░' * (25 - bar_len)
            lines.append(f"  {name:<16} {b['range']:<14} {b['pct']:>5.1f}% {b['db']:>7.1f}")
            lines.append(f"  {'':16} {bar}")

        lines.extend([
            "", f"  НЧ {r['pct_low']:.0f}% | СЧ {r['pct_mid']:.0f}% | ВЧ {r['pct_high']:.0f}%",
            f"  Центроид: {r['spectral_centroid_hz']:.0f} Гц  "
            f"({'тёмный' if r['spectral_centroid_hz'] < 1500 else 'нормальный' if r['spectral_centroid_hz'] < 3000 else 'яркий'})",
            "", f"{'─' * 60}",
            f"🔊 СТЕРЕО",
            f"  Моно: {'Да' if r['is_mono'] else 'Нет'}",
            f"  Ширина: {r['stereo_width']:.3f}  "
            f"({'моно' if r['stereo_width'] < 0.05 else 'узко' if r['stereo_width'] < 0.2 else 'норм' if r['stereo_width'] < 0.5 else 'широко'})",
            f"  Корреляция L/R: {r['stereo_corr']:.3f}",
            "", f"{'─' * 60}",
            f"🎵 ХАРАКТЕР: {TrackAnalyzer.GENRE_PROFILES.get(r['character'], {}).get('label', r['character'])}",
            "", f"{'═' * 60}",
            f"⚠ ПРОБЛЕМЫ ({len(r['issues'])})", f"{'═' * 60}",
        ])
        for _, title, desc in r['issues']:
            lines.extend([f"  {title}", f"    → {desc}", ""])

        lines.extend([f"{'═' * 60}", f"💡 РЕКОМЕНДАЦИИ", f"{'═' * 60}"])
        for rec in r['recommendations']:
            lines.append(f"  {rec}")

        s = r.get('suggested_settings', {})
        if s:
            lines.extend([
                "", f"{'═' * 60}",
                f"🎛 НАСТРОЙКИ (кнопка «Применить»)", f"{'═' * 60}",
                f"  EQ НЧ:    {s.get('eq_bass', 0):+.1f} дБ",
                f"  EQ СЧ:    {s.get('eq_mid', 0):+.1f} дБ",
                f"  EQ ВЧ:    {s.get('eq_high', 0):+.1f} дБ",
                f"  Комп:     {s.get('comp_threshold', 0):.0f} дБ, ratio {s.get('comp_ratio', 2):.1f}",
                f"  Лимитер:  {s.get('limiter', -0.5):.1f} дБ",
                f"  Эксайтер: {s.get('exciter', 1.0):.1f}",
                f"  Реверб:   {s.get('reverb_wet', 0):.2f}",
            ])
        lines.extend(["", f"{'═' * 60}"])
        t.insert("1.0", "\n".join(lines))

    def _apply_suggestions(self):
        if not self._suggested:
            messagebox.showinfo("!", "Сначала выполните анализ")
            return
        s = self._suggested
        self.eq_bass_gain.set(round(s.get('eq_bass', 0), 1))
        self.eq_mid_gain.set(round(s.get('eq_mid', 0), 1))
        self.eq_high_gain.set(round(s.get('eq_high', 0), 1))
        self.compressor_threshold.set(round(s.get('comp_threshold', -18)))
        self.compressor_ratio.set(round(s.get('comp_ratio', 3), 1))
        self.exciter_drive.set(round(s.get('exciter', 1.0), 1))
        self.reverb_wet.set(round(s.get('reverb_wet', 0), 2))
        self.reverb_room_size.set(round(s.get('reverb_room', 0.3), 1))
        self.limiter_threshold.set(round(s.get('limiter', -0.5), 1))
        self._status("Рекомендации применены → вкладка Улучшение", Theme.SUCCESS)
        self.notebook.select(1)

    # ── Антидетект ──
    def _do_antidetect(self):
        inp = self.ad_input.get()
        if not inp or not os.path.exists(inp):
            inp = self.output_path.get() or self.input_path.get()
            if inp:
                self.ad_input.set(inp)
        if not inp or not os.path.exists(inp):
            messagebox.showwarning("!", "Выберите файл")
            return
        if not self._begin_task("antidetect"):
            return
        if not self.ad_output.get():
            self.ad_output.set(os.path.splitext(inp)[0] + "_clean.wav")
        threading.Thread(target=self._t_antidetect, daemon=True).start()

    def _t_antidetect(self):
        inp = self.ad_input.get()
        out = self.ad_output.get()
        try:
            self._ui(self.ad_btn.config, state=tk.DISABLED)
            self._ui(self._show_pb, self.ad_pb)
            self._ui(self.ad_status.config, text="⏳ Обработка…")
            self._ui(self.ad_log.delete, "1.0", tk.END)

            settings = {
                'strip_metadata': self.ad_strip_meta.get(),
                'resample': self.ad_resample.get(),
                'micro_pitch': self.ad_micro_pitch.get(),
                'pitch_cents': self.ad_pitch_cents.get(),
                'micro_tempo': self.ad_micro_tempo.get(),
                'tempo_factor': self.ad_tempo_factor.get(),
                'analog': self.ad_analog.get(),
                'warmth': self.ad_warmth.get(),
                'analog_noise': -60,
                'room_tone': self.ad_room.get(),
                'room_level': self.ad_room_level.get(),
                'stereo_humanize': self.ad_stereo.get(),
                'vinyl': self.ad_vinyl.get(),
                'dither': self.ad_dither.get(),
            }

            processor = AntiDetectProcessor(inp)

            def safe_log(msg):
                self._ui(lambda: (self.ad_log.insert(tk.END, msg + "\n"),
                                  self.ad_log.see(tk.END)))

            audio, sr = processor.process(settings, log_cb=safe_log)

            write_audio(out, audio, sr, subtype='PCM_24', format='WAV')

            self._ui(lambda: (self.ad_log.insert(tk.END, f"\n💾 Сохранено: {out}\n"),
                              self.ad_log.see(tk.END)))
            self._status("Анти-детект завершён ✓", Theme.SUCCESS)
            self._ui(self.ad_status.config, text="✓ Готово")
            self._ui(messagebox.showinfo, "Готово", f"Сохранено:\n{out}")

        except Exception as e:
            LOGGER.exception("Antidetect failed")
            self._status(f"Ошибка: {e}", Theme.DANGER)
            self._ui(self.ad_status.config, text="")
            self._ui(messagebox.showerror, "Ошибка", str(e))
        finally:
            self._end_task("antidetect")
            self._ui(self._hide_pb, self.ad_pb)
            self._ui(self.ad_btn.config, state=tk.NORMAL)

    def _tab_system(self):
        c = ttk.Frame(self.system_frame, padding=16)
        c.pack(fill=tk.BOTH, expand=True)
        ttk.Label(c, text="Системная диагностика",
                  style="Header.TLabel").pack(anchor=tk.W)
        ttk.Label(c, text="Показывает версии зависимостей и состояние окружения",
                  style="Sub.TLabel").pack(anchor=tk.W, pady=(0, 10))
        toolbar = ttk.Frame(c)
        toolbar.pack(fill=tk.X, pady=(0, 8))
        ttk.Button(toolbar, text="Обновить", command=self._refresh_system_check, width=16).pack(side=tk.LEFT)
        self.system_text = scrolledtext.ScrolledText(
            c, height=28, wrap=tk.WORD, font=("Consolas", 10),
            bg=Theme.BG2, fg=Theme.FG, insertbackground=Theme.FG,
            selectbackground=Theme.ACCENT, relief='flat')
        self.system_text.pack(fill=tk.BOTH, expand=True)
        self.system_text.bind("<Key>", self._log_key_filter)
        self._refresh_system_check()

    def _refresh_system_check(self):
        report = run_system_check()
        lines = [
            f"Python:   {report['python']}",
            f"Platform: {report['platform']}",
            "",
            "Modules:",
        ]
        for name, status in report["modules"].items():
            lines.append(f"  {name:<12} {status}")
        self.system_text.delete("1.0", tk.END)
        self.system_text.insert("1.0", "\n".join(lines))

    def __del__(self):
        if hasattr(self, '_rteq'):
            self._rteq.cleanup()


if __name__ == "__main__":
    root = tk.Tk()
    app = AudioEnhancerGUI(root)
    root.mainloop()
