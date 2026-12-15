import os
import queue
import sys
import subprocess
import tempfile
import threading
import time as _time
import logging
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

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
from ui.menubar import (bind_shortcuts, build_menubar, build_menubar_custom,
                        menu_entries, menu_state, shortcut_text)
from ui.dnd import install as install_dnd, reason_unavailable as dnd_unavailable

from app.presets import get_preset, preset_names
from app.settings import (DEFAULTS, MAX_RECENT_FILES, SettingsStore,
                          default_settings_path, sanitize as sanitize_settings)
from core.analyzer import TrackAnalyzer
from core.cancel import CancelToken, Cancelled
from core.confidence import (analyse_confidence, CELL_NOISE, CELL_SIGNAL,
                             CELL_UNCERTAIN)
from core.noise_estimate import estimate_noise_two_ways
from core.room import measure_room, reduce_reverb
from core.auto_master import auto_master
from core.restorer import AudioRestorer
from core.realtime_eq import RealtimeEQ
from core.separator import AIStemSeparator
from core.antidetect import AntiDetectProcessor
from core.antidetect_settings import collect_postprocess_settings
from core.mixer import mix_stems
from shared.audio_io import get_audio_duration, load_audio, write_audio
from shared.loudness import measure_loudness
from shared.spectral import average_power_spectrum
from shared.system_check import run_system_check

LOGGER = logging.getLogger(__name__)

# Formats the loader can read. Every open dialog builds its filter from here so
# the tabs cannot disagree about what is selectable.
AUDIO_EXTENSIONS = ("*.wav", "*.flac", "*.mp3", "*.ogg")
# soundfile has no MP4 support, so .m4a only works through audioread with
# ffmpeg or gstreamer present. Offering it unconditionally meant that picking
# such a file failed on load with "no backend available".
M4A_PATTERN = "*.m4a"


def _can_decode_m4a():
    """True when audioread found a backend that can open MPEG-4 audio."""
    try:
        import audioread
        backends = audioread.available_backends()
    except Exception:
        return False
    names = {getattr(backend, "__name__", "").lower() for backend in backends}
    # RawAudioFile only reads WAV; GstAudioFile/FFmpegAudioFile decode m4a.
    return bool(names - {"rawaudiofile"})


def audio_filetypes():
    """Filter list for an open dialog, including .m4a only when decodable."""
    patterns = list(AUDIO_EXTENSIONS)
    if _can_decode_m4a():
        patterns.append(M4A_PATTERN)
    return [("Audio", " ".join(patterns)), ("All files", "*.*")]

def _dark_log(parent, **kw):
    """ScrolledText with a themed scrollbar.

    ``scrolledtext.ScrolledText`` builds a classic ``tk.Scrollbar``, which Tk
    does not let ttk.Style touch: on every page with a log (analysis, system,
    AI) it showed as a bright white strip down the right edge of a dark panel.
    The text widget is kept, the scrollbar is replaced with ``ttk.Scrollbar``.
    """
    text = tk.Text(parent, **kw)
    bar = ttk.Scrollbar(parent, orient=tk.VERTICAL, command=text.yview)
    text.configure(yscrollcommand=bar.set)
    return text, bar


def _uses_grid(widget):
    """True when ``widget``'s parent lays its children out with grid.

    Tk refuses to mix pack and grid in one container, and the failure is easy
    to swallow: a ``pack()`` call inside a grid container raises TclError, and
    code that wraps progress-bar setup in try/except then leaves the bar
    invisible instead of crashing. Asking the parent which manager it already
    uses keeps the two pages working without duplicating the logic.
    """
    try:
        return (bool(widget.master.grid_slaves())
                and not widget.master.pack_slaves())
    except Exception:
        return False




class _ScrollablePage:
    """A notebook page whose content scrolls vertically.

    The first real Windows screenshot showed the 1024x768 runner screen
    cutting the restore page off mid-way: the parameters card was clipped and
    there was no way to reach the rest. A fixed window size is not the answer
    - the content genuinely needs more height than a small screen offers - so
    the page scrolls inside its tab while the action bar stays put.
    """

    def __init__(self, host, background):
        self.container = host
        # yscrollincrement keeps wheel steps uniform; without it Tk scrolls
        # by a fraction of the viewport and the scrollbar thumb jumps.
        self.canvas = tk.Canvas(host, highlightthickness=0, bd=0,
                                background=background, yscrollincrement=24)
        # The inner frame must be a child of the canvas. As a sibling it was
        # created first and the canvas, packed afterwards, stacked on top of
        # it: the page rendered completely blank (seen on the next real
        # screenshot after scrolling was added).
        self.inner = ttk.Frame(self.canvas)
        self.scrollbar = ttk.Scrollbar(host, orient=tk.VERTICAL,
                                       command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self._window = self.canvas.create_window((0, 0), window=self.inner,
                                                 anchor=tk.NW)
        self._scrollbar_visible = False

        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.inner.bind("<Configure>", self._on_inner_configure, add="+")
        self.canvas.bind("<Configure>", self._on_canvas_configure, add="+")
        self.canvas.bind_all("<MouseWheel>", self._on_wheel, add="+")
        self.canvas.bind_all("<Button-4>", self._on_wheel, add="+")
        self.canvas.bind_all("<Button-5>", self._on_wheel, add="+")

    # -- geometry ---------------------------------------------------------
    def _on_inner_configure(self, _event=None):
        try:
            self.canvas.configure(scrollregion=self.canvas.bbox("all"))
            self._sync_scrollbar()
        except Exception:
            pass

    def _on_canvas_configure(self, event=None):
        try:
            width = event.width if event is not None else self.canvas.winfo_width()
            self.canvas.itemconfigure(self._window, width=width)
            self._sync_scrollbar()
        except Exception:
            pass

    def _sync_scrollbar(self):
        """Show the scrollbar only when the content is taller than the view."""
        try:
            needed = self.inner.winfo_reqheight() > self.canvas.winfo_height()
        except Exception:
            needed = False
        if needed and not self._scrollbar_visible:
            self.scrollbar.pack(side=tk.RIGHT, fill=tk.Y, before=self.canvas)
            self._scrollbar_visible = True
        elif not needed and self._scrollbar_visible:
            self.scrollbar.pack_forget()
            self._scrollbar_visible = False

    # -- wheel ------------------------------------------------------------
    def _contains(self, widget):
        here = widget
        while here is not None:
            if here is self.canvas or here is self.inner:
                return True
            here = getattr(here, "master", None)
        return False

    def _on_wheel(self, event):
        try:
            widget = event.widget
            if not self._contains(widget):
                return
            if getattr(event, "num", None) == 4 or getattr(event, "delta", 0) > 0:
                step = -1
            elif getattr(event, "num", None) == 5 or getattr(event, "delta", 0) < 0:
                step = 1
            else:
                return
            self.canvas.yview_scroll(step * 3, "units")
        except Exception:
            pass

class AudioEnhancerGUI:
    def _stored(self, key):
        """Return the saved value for ``key``, or its factory default."""
        return self._settings.get(key, DEFAULTS.get(key))

    def _fit_window(self):
        """Size the window to the screen instead of a fixed 1200x920.

        A 920 px tall window does not fit a 1366x768 laptop: the bottom rows
        (progress bars and action buttons) ended up off-screen and the fixed
        ``minsize(1100, 800)`` made the window impossible to shrink.
        """
        try:
            screen_w = int(self.root.winfo_screenwidth())
            screen_h = int(self.root.winfo_screenheight())
        except Exception:
            screen_w, screen_h = 1200, 920
        width = max(900, min(1200, int(screen_w * 0.86)))
        height = max(600, min(920, int(screen_h * 0.86)))
        x = max(0, (screen_w - width) // 2)
        y = max(0, (screen_h - height) // 3)
        self.root.geometry(f"{width}x{height}+{x}+{y}")
        self.root.minsize(min(900, width), min(600, height))

    def __init__(self, root):
        self.root = root
        self.root.title("🎵 Audio Restorer + AI")
        self._fit_window()
        Theme.apply(root)

        # Settings are read before any widget exists so every variable can be
        # created with the stored value instead of being corrected afterwards.
        self._settings_store = SettingsStore()
        self._settings = self._settings_store.load()
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        # ── Пути ──
        self.input_path = tk.StringVar(value=self._stored("last_input"))
        self.output_path = tk.StringVar(value=self._stored("last_output"))
        self.auto_master_input = tk.StringVar()
        self.auto_master_output = tk.StringVar()
        self.auto_master_target_lufs = tk.DoubleVar(value=self._stored("auto_master_target_lufs"))
        self.auto_master_true_peak = tk.DoubleVar(value=self._stored("auto_master_true_peak"))
        self.ai_input_path = tk.StringVar()
        self.ai_output_folder = tk.StringVar(value=self._stored("ai_output_folder"))
        self.ai_model_var = tk.StringVar(value=self._stored("ai_model"))

        # ── Восстановление ──
        self.noise_reduction = tk.BooleanVar(value=self._stored("noise_reduction"))
        self.noise_prop = tk.DoubleVar(value=self._stored("noise_prop"))
        self.gate_enabled = tk.BooleanVar(value=self._stored("gate_enabled"))
        self.gate_threshold = tk.DoubleVar(value=self._stored("gate_threshold"))
        self.gate_ratio = tk.DoubleVar(value=self._stored("gate_ratio"))
        self.deesser = tk.BooleanVar(value=self._stored("deesser"))

        # ── Улучшение ──
        self.eq_bass_gain = tk.DoubleVar(value=self._stored("eq_bass_gain"))
        self.eq_mid_gain = tk.DoubleVar(value=self._stored("eq_mid_gain"))
        self.eq_high_gain = tk.DoubleVar(value=self._stored("eq_high_gain"))
        self.compressor_threshold = tk.DoubleVar(value=self._stored("compressor_threshold"))
        self.compressor_ratio = tk.DoubleVar(value=self._stored("compressor_ratio"))
        self.output_gain_db = tk.DoubleVar(value=self._stored("output_gain_db"))
        self.reverb_wet = tk.DoubleVar(value=self._stored("reverb_wet"))
        self.reverb_room_size = tk.DoubleVar(value=self._stored("reverb_room_size"))
        self.limiter_threshold = tk.DoubleVar(value=self._stored("limiter_threshold"))

        # ── Микшер ──
        self.stem_paths = {}
        self.stem_volumes = {}
        for stem in ['vocals', 'drums', 'bass', 'other', 'guitar', 'piano']:
            self.stem_paths[stem] = tk.StringVar()
            self.stem_volumes[stem] = tk.DoubleVar(value=1.0)
        self.mix_output_path = tk.StringVar(value=self._stored("mix_output_path"))

        # ── Антидетект ──
        self.ad_input = tk.StringVar()
        self.ad_output = tk.StringVar()
        self.ad_resample = tk.BooleanVar(value=self._stored("ad_resample"))
        self.ad_micro_pitch = tk.BooleanVar(value=self._stored("ad_micro_pitch"))
        self.ad_pitch_cents = tk.DoubleVar(value=self._stored("ad_pitch_cents"))
        self.ad_micro_tempo = tk.BooleanVar(value=self._stored("ad_micro_tempo"))
        self.ad_tempo_factor = tk.DoubleVar(value=self._stored("ad_tempo_factor"))
        self.ad_analog = tk.BooleanVar(value=self._stored("ad_analog"))
        self.ad_warmth = tk.DoubleVar(value=self._stored("ad_warmth"))
        self.ad_room = tk.BooleanVar(value=self._stored("ad_room"))
        self.ad_room_level = tk.DoubleVar(value=self._stored("ad_room_level"))
        self.ad_stereo = tk.BooleanVar(value=self._stored("ad_stereo"))
        self.ad_vinyl = tk.BooleanVar(value=self._stored("ad_vinyl"))
        self.ad_dither = tk.BooleanVar(value=self._stored("ad_dither"))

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
        self._playback_lock = threading.RLock()
        self._playback_generation = 0

        # ── Realtime EQ ──
        self.progress_labels = {}
        # Cancel tokens let a long run be stopped without killing the app.
        self._cancel_tokens = {}
        self._rteq = RealtimeEQ()
        self._rteq_playing = False
        self._rteq_play_id = 0
        self._rteq_position = 0.0
        self._rteq_start = 0.0
        self._rteq_offset = 0.0
        self._rteq_debounce_id = None
        self._rteq_auto = tk.BooleanVar(value=True)
        self._rteq_request_id = 0
        self._rteq_loading = False
        self._rteq_load_callbacks = []
        self._mix_request_id = 0
        self._busy_tasks = set()
        self._task_lock = threading.Lock()
        self._ui_queue = queue.Queue()
        self._closing = False
        self._system_check_running = False
        # Folder of the newest saved result, for «Файл → Открыть папку с
        # результатом» (№14). Empty until the first save.
        self._last_result = ""

        # ══ СТРОИТЬ UI ТОЛЬКО ПОСЛЕ ВСЕХ ПЕРЕМЕННЫХ ══
        self._build_ui()
        self._rebuild_menubar()
        self._install_shortcuts()
        self._install_drag_and_drop()
        # Restore the page the user was on, so a restart continues the workflow.
        self._restore_active_page(self._settings.get("active_tab"))
        if self._settings_store.error:
            self._status(self._settings_store.error, Theme.WARN)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(20, self._process_ui_queue)

    def _install_drag_and_drop(self):
        """Accept a dropped audio file; stay usable when TkDND is missing."""
        dropped = install_dnd(
            self.root, self._on_file_dropped,
            accept=lambda path: os.path.splitext(path)[1].lower() in
            tuple(ext.replace("*", "") for ext in AUDIO_EXTENSIONS))
        self._dnd_enabled = dropped
        if not dropped:
            reason = dnd_unavailable()
            LOGGER.info("Drag and drop unavailable: %s", reason)
            # The log is not something a user reads, and a missing drop target
            # is confusing when every other app has one, so say it once in the
            # status bar instead of staying silent.
            self._status("Перетаскивание файлов недоступно — открывайте "
                         "через «Файл → Открыть»", Theme.WARN)

    def _on_file_dropped(self, path):
        """Handle a file dropped anywhere on the window."""
        if not os.path.exists(path):
            self._status(f"Файл не найден: {path}", Theme.DANGER)
            return
        self.input_path.set(path)
        self.output_path.set(os.path.splitext(path)[0] + "_restored.wav")
        self._remember_recent(path)
        self._status(f"Загружен: {os.path.basename(path)} — вкладка «Восстановление»",
                     Theme.SUCCESS)

    def _install_shortcuts(self):
        """Bind keyboard accelerators listed in ``ui.menubar.SHORTCUTS``."""
        commands = {
            "<Control-o>": self._pick_input,
            "<Control-s>": self._save_as_current_tab,
            "<Control-Return>": self._run_current_tab,
            # Ctrl+Z is undo inside a text field; the tab reset moved to
            # Ctrl+Shift+Z so it never fights the field's own undo.
            "<Control-Shift-z>": self._reset_current_tab,
            "<Control-comma>": lambda: self._open_folder(
                default_settings_path().parent, "настроек"),
            "<Control-0>": self._reset_plot_zoom,
            "<Control-q>": self._on_close,
            "<F1>": self._show_shortcuts,
            "<F5>": self._refresh_system_check,
        }
        self._installed_shortcuts = bind_shortcuts(self.root, commands)

    # ── Утилиты ────────────────────────────────
    def _ui(self, fn, *a, **kw):
        """Run UI work on the Tk thread without calling Tcl from workers."""
        if threading.current_thread() is threading.main_thread():
            if not self._closing:
                fn(*a, **kw)
        elif not self._closing:
            self._ui_queue.put((fn, a, kw))

    def _process_ui_queue(self):
        if self._closing:
            return
        while True:
            try:
                fn, args, kwargs = self._ui_queue.get_nowait()
            except queue.Empty:
                break
            try:
                fn(*args, **kwargs)
            except tk.TclError:
                LOGGER.debug("Discarding UI update after widget teardown", exc_info=True)
            except Exception:
                LOGGER.exception("UI update failed")
        try:
            self.root.after(20, self._process_ui_queue)
        except tk.TclError:
            self._closing = True

    # ── Пресеты ───────────────────────────────
    def _build_preset_picker(self, parent, kind, var_map, title=None,
                             layout="pack", row=2):
        """Build a one-click preset row and place it in ``parent``.

        This used to be a read-only dropdown plus an "Применить" button. Two
        clicks for the single most common action, with the names hidden until
        the list was opened. Presets are now chips: the name is visible, the
        description appears above them, and one click applies.

        Tk forbids mixing geometry managers inside one container: the
        restoration tab packs its children, the enhancement tab grids them. A
        preset block that always called ``pack`` therefore crashed the whole
        window on the enhancement tab, so ``layout`` states which manager the
        caller's container already uses.
        """
        title = title or "✨  Пресеты"
        frame = ttk.LabelFrame(parent, text=title, padding=10)
        if layout == "pack":
            frame.pack(fill=tk.X, pady=(0, 10))
        else:
            frame.grid(row=row, column=0, sticky=tk.EW, pady=(0, 10))

        presets = preset_names(kind)
        names = [name for name, _ in presets]
        descriptions = dict(presets)
        choice = tk.StringVar(value=names[0] if names else "")

        description = ttk.Label(frame, text="", style="Hint.TLabel",
                                wraplength=760, justify=tk.LEFT)
        description.grid(row=0, column=0, columnspan=6, sticky=tk.W,
                         pady=(0, 8))

        def apply(name):
            try:
                settings = get_preset(kind, name)
            except KeyError:
                self._status("Пресет не найден", Theme.DANGER)
                return
            for key, value in settings.items():
                variable = var_map.get(key)
                if variable is not None:
                    variable.set(value)
            choice.set(name)
            description.config(text=descriptions.get(name, ""))
            for chip_name, chip in chips.items():
                # The chip that is applied is the only one that stays lit;
                # a row of nine identical buttons tells the user nothing.
                chip.configure(style="ChipOn.TButton" if chip_name == name
                               else "Chip.TButton")
            self._status(f"Пресет «{name}» применён", Theme.SUCCESS)

        chips = {}
        columns = 3
        for index, name in enumerate(names):
            # Short label on the chip, full text in the description and the
            # tooltip: the whole name does not fit on a chip without wrapping.
            chip = ttk.Button(frame, text=name, style="Chip.TButton",
                              command=lambda item=name: apply(item))
            chip.grid(row=1 + index // columns, column=index % columns,
                      sticky=tk.EW, padx=(0, 6), pady=(0, 6))
            ToolTip(chip, descriptions.get(name, name))
            chips[name] = chip
        for column in range(columns):
            frame.columnconfigure(column, weight=1)

        if names:
            description.config(text=descriptions.get(names[0], ""))
            chips[names[0]].configure(style="Chip.TButton")
        return frame

    def _preset_vars(self, kind):
        """Return the variable map for ``kind`` ("restore"/"enhance")."""
        if kind == "restore":
            return {
                "noise_reduction": self.noise_reduction,
                "noise_prop": self.noise_prop,
                "gate_enabled": self.gate_enabled,
                "gate_threshold": self.gate_threshold,
                "gate_ratio": self.gate_ratio,
                "deesser": self.deesser,
            }
        return {
            "eq_bass_gain": self.eq_bass_gain,
            "eq_mid_gain": self.eq_mid_gain,
            "eq_high_gain": self.eq_high_gain,
            "compressor_threshold": self.compressor_threshold,
            "compressor_ratio": self.compressor_ratio,
            "output_gain_db": self.output_gain_db,
            "reverb_wet": self.reverb_wet,
            "reverb_room_size": self.reverb_room_size,
            "limiter_threshold": self.limiter_threshold,
        }

    # ── Настройки ─────────────────────────────
    def _collect_settings(self):
        """Snapshot everything worth keeping between runs."""
        snapshot = dict(self._settings)
        for key, var in (
            ("noise_reduction", self.noise_reduction),
            ("noise_prop", self.noise_prop),
            ("gate_enabled", self.gate_enabled),
            ("gate_threshold", self.gate_threshold),
            ("gate_ratio", self.gate_ratio),
            ("deesser", self.deesser),
            ("eq_bass_gain", self.eq_bass_gain),
            ("eq_mid_gain", self.eq_mid_gain),
            ("eq_high_gain", self.eq_high_gain),
            ("compressor_threshold", self.compressor_threshold),
            ("compressor_ratio", self.compressor_ratio),
            ("output_gain_db", self.output_gain_db),
            ("reverb_wet", self.reverb_wet),
            ("reverb_room_size", self.reverb_room_size),
            ("limiter_threshold", self.limiter_threshold),
            ("auto_master_target_lufs", self.auto_master_target_lufs),
            ("auto_master_true_peak", self.auto_master_true_peak),
            ("ai_model", self.ai_model_var),
            ("ai_output_folder", self.ai_output_folder),
            ("ad_resample", self.ad_resample),
            ("ad_micro_pitch", self.ad_micro_pitch),
            ("ad_pitch_cents", self.ad_pitch_cents),
            ("ad_micro_tempo", self.ad_micro_tempo),
            ("ad_tempo_factor", self.ad_tempo_factor),
            ("ad_analog", self.ad_analog),
            ("ad_warmth", self.ad_warmth),
            ("ad_room", self.ad_room),
            ("ad_room_level", self.ad_room_level),
            ("ad_stereo", self.ad_stereo),
            ("ad_vinyl", self.ad_vinyl),
            ("ad_dither", self.ad_dither),
            ("last_input", self.input_path),
            ("last_output", self.output_path),
            ("mix_output_path", self.mix_output_path),
        ):
            try:
                snapshot[key] = var.get()
            except Exception:
                # A variable destroyed during shutdown must not lose the rest.
                continue
        try:
            snapshot["stem_volumes"] = {
                name: var.get() for name, var in self.stem_volumes.items()
            }
        except Exception:
            pass
        try:
            # The page name, not the notebook index: with grouping, index 1 is
            # a whole group ("Прослушивание"), so a stored number would reopen
            # the wrong page after a restart.
            snapshot["active_tab"] = self._current_page()
        except Exception:
            pass
        return snapshot

    def _save_settings(self):
        """Persist the current state; report a failure without blocking exit."""
        self._settings = self._collect_settings()
        if not self._settings_store.save(self._settings):
            LOGGER.warning("Settings not saved: %s", self._settings_store.error)

    def _remember_recent(self, path):
        """Move ``path`` to the front of the recent list and rebuild the menu."""
        if not path:
            return
        self._settings = self._settings_store.push_recent(self._settings, path)
        self._settings["recent_files"] = self._settings["recent_files"][
            :MAX_RECENT_FILES]
        self._rebuild_menubar()

    # ── Меню и горячие клавиши ────────────────
    def _menu_state(self):
        """What the menu may offer right now: page, run state, file chosen."""
        try:
            page = self._current_page()
        except Exception:
            page = "restore"
        busy = bool(getattr(self, "_busy_tasks", ()))
        can_stop = any(not token.cancelled
                       for token in getattr(self, "_cancel_tokens", {}).values())
        return menu_state(page, busy=busy, can_stop=can_stop,
                          has_file=self._has_any_file(),
                          has_result=bool(
                              getattr(self, "_last_result", "")))

    def _has_any_file(self):
        """True when a file is picked anywhere the analysis tools can read."""
        for name in ("analyze_path", "input_path", "ad_input",
                     "auto_master_input", "ai_input_path"):
            var = getattr(self, name, None)
            try:
                if var is not None and var.get():
                    return True
            except Exception:
                continue
        return False

    def _rebuild_menubar(self):
        """(Re)build the menu so "Недавние" and the enabled items are current.

        A themed bar made of ttk widgets replaces tk.Menu: on Windows the
        native menu ignores colour options, so the bar stayed white across the
        top of a dark window (confirmed on a real screenshot). The classic
        menu is kept as a fallback for builds without ttk.

        Called on recent-file changes, on page changes and when a task starts
        or ends: items the current page cannot perform are greyed out instead
        of writing a status line after the click.
        """
        recent = self._settings.get("recent_files", [])
        state = self._menu_state()
        menus = menu_entries(self._menu_actions(), recent, self._open_recent,
                             state=state)
        if self._menu_bar is not None:
            self._menu_bar.refresh(menus)
            return
        try:
            self._menu_bar = build_menubar_custom(
                self.root, self._menu_actions(),
                recent_files=recent, on_open_recent=self._open_recent,
                theme=Theme, state=state,
            )
            self._menu_bar.frame.grid(row=0, column=0, sticky="ew")
        except Exception:
            LOGGER.debug("Custom menu bar unavailable, using tk.Menu",
                         exc_info=True)
            self._menu_bar = None
            self._menubar = build_menubar(
                self.root, self._menu_actions(),
                recent_files=recent, on_open_recent=self._open_recent,
                theme=Theme, state=state,
            )

    def _menu_actions(self):
        return {
            "open": self._pick_input,
            "run": self._run_current_tab,
            "save": self._save_as_current_tab,
            "stop": self._cancel_current_task,
            "reset": self._reset_current_tab,
            "clear_recent": self._clear_recent,
            "reset_zoom": self._reset_plot_zoom,
            "confidence_map": self._show_confidence_map,
            "room": self._show_room_tool,
            "noise_check": self._show_noise_check,
            "system_check": self._refresh_system_check,
            "open_config": lambda: self._open_folder(
                default_settings_path().parent, "настроек"),
            "open_logs": lambda: self._open_folder(
                os.path.join(os.path.dirname(os.path.dirname(
                    os.path.abspath(__file__))), "logs"), "логов"),
            "open_result": self._open_result_folder,
            "shortcuts": self._show_shortcuts,
            "about": self._show_about,
            "quit": self._on_close,
        }

    def _open_folder(self, path, what):
        """Open a folder in the file manager; explain when it fails."""
        try:
            os.makedirs(path, exist_ok=True)
        except OSError as exc:
            messagebox.showerror("Папка недоступна",
                                 f"Не удалось создать папку {what}:\n{exc}")
            return
        try:
            if os.name == "nt":
                os.startfile(path)  # noqa: S606 - the path is built in-app
            elif sys.platform == "darwin":
                subprocess.Popen(["open", path])
            else:
                subprocess.Popen(["xdg-open", path])
        except Exception as exc:
            # Headless Linux, missing xdg-open, restricted shell: show the
            # path instead of failing silently.
            messagebox.showinfo(
                f"Папка {what}", f"{path}\n\nОткрыть автоматически не "
                f"удалось ({exc}). Путь скопирован выше.")

    def _result_folder(self, path):
        """The folder to open for a saved result: the path itself when it is
        a directory (AI stems), the parent when it is a file."""
        return path if os.path.isdir(path) else (os.path.dirname(path) or ".")

    def _notify_saved(self, path, extra="", label="Сохранено"):
        """Report a finished save and offer to open its folder (№14).

        A bare showinfo ended the flow with nowhere to go next; asking
        «Открыть папку?» here plus «Файл → Открыть папку с результатом»
        in the menu gives the result a destination.
        """
        self._last_result = path
        text = f"{label}:\n{path}"
        if extra:
            text += f"\n\n{extra}"
        if messagebox.askyesno(
                "Готово", f"{text}\n\nОткрыть папку с результатом?"):
            self._open_folder(self._result_folder(path), "результата")

    def _open_result_folder(self):
        """Menu action: open the folder of the last saved result (№14)."""
        path = getattr(self, "_last_result", "")
        if not path:
            self._status("Пока нечего открывать — результат ещё не сохранялся",
                         Theme.WARN)
            return
        self._open_folder(self._result_folder(path), "результата")

    def _show_shortcuts(self):
        messagebox.showinfo(
            "Горячие клавиши",
            "Работают в любом месте окна:\n\n" + shortcut_text())

    def _show_about(self):
        messagebox.showinfo(
            "О программе",
            "Audio Restorer + AI\n\n"
            "Восстановление, улучшение, автомастеринг, анализ и разделение "
            "на стемы.\n\n"
            f"Настройки: {default_settings_path()}\n"
            "Логи: logs/app.log рядом с программой")

    def _open_recent(self, path):
        """Load a file from the "Недавние" menu."""
        if not path or not os.path.exists(path):
            messagebox.showwarning("Файл не найден",
                                   f"Файл больше не существует:\n{path}")
            self._settings = sanitize_settings(self._settings)
            self._rebuild_menubar()
            return
        self.input_path.set(path)
        self.output_path.set(os.path.splitext(path)[0] + "_restored.wav")
        self.notebook.select(0)
        self._status(f"Выбран: {os.path.basename(path)}", Theme.ACCENT_TEXT)

    def _clear_recent(self):
        self._settings["recent_files"] = []
        self._rebuild_menubar()
        self._status("Список недавних файлов очищен", Theme.FG_DIM)

    # ── Действия из меню и хоткеев ────────────
    def _current_tab_index(self):
        try:
            return self.notebook.index(self.notebook.select())
        except Exception:
            return 0

    def _current_page(self):
        """Name of the page the user is looking at ("restore", "enhance", ...).

        The old code keyed these actions off the notebook index, which worked
        only while there were nine flat tabs: page 0 was restore, page 5 was
        mix. Grouping the pages made those numbers meaningless - index 1 is now
        a whole group, not "enhance" - so the key is the page name, which
        survives any regrouping.
        """
        try:
            group_index = self.notebook.index(self.notebook.select())
            _group_title, keys = self.GROUPS[group_index]
            if len(keys) == 1:
                return keys[0]
            sub = self._subbooks.get(keys[0])
            if sub is None:
                return keys[0]
            return keys[sub.index(sub.select())]
        except Exception:
            LOGGER.debug("Could not resolve the active page", exc_info=True)
            return "restore"

    def _show_page(self, name):
        """Open the group (and sub-tab) that holds page ``name``."""
        for group_index, (_title, keys) in enumerate(self.GROUPS):
            if name not in keys:
                continue
            self.notebook.select(group_index)
            if len(keys) > 1:
                sub = self._subbooks.get(name)
                if sub is not None:
                    sub.select(keys.index(name))
            return True
        return False

    def _restore_active_page(self, saved):
        """Accept a page name, and a legacy tab index from older settings.

        Settings written before the pages were grouped stored an int. Those
        files are still on disk, so the old numbering is translated once
        instead of being dropped and surprising the user with a jump to the
        first tab.
        """
        if isinstance(saved, str) and saved:
            try:
                self._show_page(saved)
            except Exception:
                LOGGER.debug("Could not reopen page %r", saved, exc_info=True)
            return
        if isinstance(saved, int) and not isinstance(saved, bool):
            legacy = [page[2] for page in self.PAGES]
            if 0 <= saved < len(legacy):
                try:
                    self._show_page(legacy[saved])
                except Exception:
                    LOGGER.debug("Could not reopen legacy tab %r", saved,
                                 exc_info=True)

    # Pages that actually process audio, and what each one runs. One table for
    # "Запустить" and the Run button, so they cannot drift apart.
    RUN_HANDLERS = {
        "restore": "_do_restore",
        "enhance": "_do_enhance",
        "auto_master": "_do_auto_master",
        "ai": "_do_ai",
        "mix": "_save_mix",
        "analyze": "_do_analyze",
        "antidetect": "_do_antidetect",
    }

    def _run_current_tab(self):
        """Start processing for whichever page is open."""
        page = self._current_page()
        name = self.RUN_HANDLERS.get(page)
        if name is None:
            self._status("Здесь нечего запускать — откройте вкладку "
                         "«Обработка»", Theme.WARN)
            return
        getattr(self, name)()

    def _save_as_current_tab(self):
        """Ctrl+S: pick the destination file first, then run the page.

        "Запустить" and "Сохранить" used to call the same handler, so the menu
        offered a choice that did nothing: on restore, enhance, auto-master and
        mix both started the same job. Now the difference is real — this asks
        where the result goes, then runs.
        """
        page = self._current_page()
        if page not in self.SAVE_TARGETS:
            self._status("Эта вкладка не сохраняет файл результата",
                         Theme.WARN)
            return
        if not self._pick_result_for(page):
            return
        self._run_current_tab()

    # Where a page's destination lives and how to ask for a new one.
    SAVE_TARGETS = {
        "restore": "output_path",
        "enhance": "output_path",
        "auto_master": "auto_master_output",
        "mix": "mix_output_path",
        "antidetect": "ad_output",
    }

    def _pick_result_for(self, page):
        """Ask for the destination of ``page``; False when the user cancels."""
        attr = self.SAVE_TARGETS.get(page)
        var = getattr(self, attr, None)
        if var is None:
            return False
        current = ""
        try:
            current = var.get() or ""
        except Exception:
            pass
        initial = os.path.basename(current) if current else ""
        initialdir = os.path.dirname(current) or None
        if not initialdir:
            source = self._source_for(page)
            if source:
                initialdir = os.path.dirname(source)
                if not initial:
                    initial = os.path.basename(
                        os.path.splitext(source)[0] + "_result.wav")
        path = filedialog.asksaveasfilename(
            defaultextension=".wav",
            filetypes=[("WAV", "*.wav")],
            initialfile=initial,
            initialdir=initialdir,
        )
        if not path:
            return False
        var.set(path)
        return True

    def _source_for(self, page):
        """The input path a page is working on, for a sensible default name."""
        names = {
            "restore": ("input_path",),
            "enhance": ("input_path",),
            "auto_master": ("auto_master_input",),
            "mix": ("ai_input_path",),
            "antidetect": ("ad_input", "output_path", "input_path"),
        }
        for name in names.get(page, ()):
            var = getattr(self, name, None)
            try:
                value = var.get() if var is not None else ""
            except Exception:
                value = ""
            if value:
                return value
        return ""

    def _reset_current_tab(self):
        page = self._current_page()
        if page == "enhance":
            self._reset_enhance()
        elif page == "restore":
            self._reset_restore()
        else:
            self._status("Сброс есть только на «Восстановлении» и «Улучшении»",
                         Theme.WARN)

    def _cancel_current_task(self):
        """Ask every running worker to stop at its next checkpoint.

        The bottom action bar offers a single Stop button, so it has to mean
        "stop whatever is running", not "stop the AI tab". Tokens are the same
        ones ``_on_close`` uses, so this cannot do anything shutdown would not.
        """
        active = [name for name, token in self._cancel_tokens.items()
                  if not token.cancelled]
        if not active:
            self._status("Нечего останавливать", Theme.FG_DIM)
            return
        for token in self._cancel_tokens.values():
            if not token.cancelled:
                token.cancel("Остановлено пользователем")
        self._status(f"Остановка: {', '.join(active)} — ждём текущего шага…",
                     Theme.WARN)
        try:
            self.stop_btn.state(["disabled"])
        except Exception:
            LOGGER.debug("Stop button state update failed", exc_info=True)

    def _set_busy(self, busy):
        """Reflect a running task on the bottom bar.

        "Остановить" is enabled only when something can actually be stopped.
        It used to light up for every task, but only the AI separation has a
        cancel token, so pressing it during restore or analysis answered
        "Нечего останавливать" -- a control that looks live and does nothing
        is worse than a disabled one.
        """
        def update():
            try:
                stoppable = any(not token.cancelled
                                for token in self._cancel_tokens.values())
                if busy:
                    self.stop_btn.state(["!disabled" if stoppable else "disabled"])
                    self.stop_btn.configure(
                        text=("⏹  Остановить" if stoppable
                              else "⏳  Не прерывается"))
                    self.run_btn.state(["disabled"])
                else:
                    self.stop_btn.state(["disabled"])
                    self.stop_btn.configure(text="⏹  Остановить")
                    self.run_btn.state(["!disabled"])
            except Exception:
                LOGGER.debug("Action bar state update failed", exc_info=True)
        try:
            self._ui(update)
        except Exception:
            update()

    def _on_close(self):
        self._closing = True
        # Long workers (Demucs) must be told to stop before Tk goes away: they
        # would otherwise keep checking checkpoints against a destroyed root.
        for token in list(self._cancel_tokens.values()):
            token.cancel("Окно закрыто")
        self._invalidate_playback()
        self._rteq.cleanup()
        # Save last, so a slow shutdown still stores what the user set.
        try:
            self._save_settings()
        except Exception:
            LOGGER.exception("Saving settings failed")
        # pygame.quit() tears down the mixer module globally: a second window in
        # the same process (tests, or a restart without a fresh interpreter)
        # would then fail to play anything. Stop the playback instead and leave
        # the module usable.
        if pygame is not None:
            try:
                pygame.mixer.music.stop()
            except Exception:
                LOGGER.debug("Stopping playback on close failed", exc_info=True)
        try:
            self.root.destroy()
        except tk.TclError:
            # Already destroyed (double close from a menu and the window button).
            pass

    def _on_tab_changed(self, _event=None):
        """Refresh the menu when the page changes.

        <<NotebookTabChanged>> fires on the group notebook and again on the
        sub-notebook for one click, and rebuilding the bar twice in a row
        flickers it. The rebuild is coalesced to the next idle turn.
        """
        if getattr(self, "_menu_bar", None) is None:
            return
        if getattr(self, "_menu_refresh_pending", False):
            return
        self._menu_refresh_pending = True

        def rebuild():
            self._menu_refresh_pending = False
            try:
                self._rebuild_menubar()
            except Exception:
                LOGGER.debug("Menu refresh after tab change failed",
                             exc_info=True)

        try:
            self.root.after_idle(rebuild)
        except Exception:
            rebuild()

    def _status(self, msg, color=Theme.FG_DIM):
        self._ui(self.status_bar.config, text=f"●●●  {msg}", foreground=color)

    def _begin_task(self, name):
        with self._task_lock:
            if name in self._busy_tasks:
                self._status("Задача уже выполняется", Theme.WARN)
                return False
            self._busy_tasks.add(name)
        self._set_busy(True)
        self._refresh_menu_state()
        return True

    def _end_task(self, name):
        with self._task_lock:
            self._busy_tasks.discard(name)
            still_busy = bool(self._busy_tasks)
        self._set_busy(still_busy)
        self._refresh_menu_state()

    def _refresh_menu_state(self):
        """Grey out menu items an idle or busy page cannot offer.

        Called from worker threads as well: _rebuild_menubar touches Tk, so
        it is marshalled to the UI queue.
        """
        try:
            self._ui(self._rebuild_menubar)
        except Exception:
            LOGGER.debug("Menu state refresh failed", exc_info=True)

    def _invalidate_playback(self):
        """Cancel all owners of pygame.mixer.music and return a new generation."""
        with self._playback_lock:
            self._playback_generation += 1
            self._play_id += 1
            self._playing = False
            self._rteq_request_id += 1
            self._rteq_playing = False
            self._rteq_load_callbacks.clear()
            self._mix_request_id += 1
            if PLAYER == "pygame":
                try:
                    pygame.mixer.music.stop()
                except Exception:
                    pass
            generation = self._playback_generation
        for label_name in ("play_lbl", "rteq_status", "mix_lbl"):
            label = getattr(self, label_name, None)
            if label is not None:
                self._ui(label.config, text="")
        return generation

    def _playback_is_current(self, generation):
        with self._playback_lock:
            return generation == self._playback_generation and not self._closing

    def _start_pygame_playback(self, path, generation, position=0.0):
        with self._playback_lock:
            if generation != self._playback_generation or self._closing:
                return False
            pygame.mixer.music.load(path)
            if generation != self._playback_generation or self._closing:
                return False
            pygame.mixer.music.play()
            if position > 0.5:
                try:
                    pygame.mixer.music.set_pos(position)
                except Exception:
                    pass
            return True

    def _pygame_playback_busy(self, generation):
        with self._playback_lock:
            if generation != self._playback_generation or self._closing:
                return False
            return pygame.mixer.music.get_busy()

    def _stop_pygame_playback_if_current(self, generation):
        with self._playback_lock:
            if generation == self._playback_generation and not self._closing:
                pygame.mixer.music.stop()

    @staticmethod
    def _fmt(s):
        s = int(s)
        return f"{s // 60}:{s % 60:02d}"

    def _show_pb(self, bar):
        if _uses_grid(bar):
            bar.grid(sticky=tk.EW, pady=4)
        else:
            bar.pack(fill=tk.X, pady=4)
        bar.start(12)

    def _hide_pb(self, bar):
        bar.stop()
        if _uses_grid(bar):
            bar.grid_remove()
        else:
            bar.pack_forget()

    # ── Прогресс с процентами и отменой ───────
    def _start_progress(self, bar):
        """Switch ``bar`` to determinate mode and show a percentage label."""
        def update():
            try:
                bar.stop()
                bar.config(mode="determinate", maximum=100, value=0)
                # Show it with whichever manager its container already uses.
                # The restoration page is a grid, the other pages pack; calling
                # pack() inside a grid container raises TclError, and the
                # try/except below would then swallow the error and leave the
                # progress bar invisible -- a silent failure, not a loud one.
                label = self.progress_labels.get(bar)
                if _uses_grid(bar):
                    bar.grid(row=99, sticky=tk.EW, pady=4)
                    if label is not None:
                        label.config(text="0%")
                        label.grid(row=100, sticky=tk.W)
                else:
                    bar.pack(fill=tk.X, pady=4)
                    if label is not None:
                        label.config(text="0%")
                        label.pack(fill=tk.X)
            except Exception:
                LOGGER.debug("Progress bar setup failed", exc_info=True)
        self._ui(update)

    def _update_progress(self, bar, percent, message=None):
        """Update bar and label from a worker thread via the UI queue."""
        def update():
            try:
                bar.config(value=percent)
                label = self.progress_labels.get(bar)
                if label is not None:
                    text = f"{percent}%"
                    if message:
                        text += f" · {message}"
                    label.config(text=text)
            except Exception:
                LOGGER.debug("Progress update failed", exc_info=True)
        self._ui(update)

    def _finish_progress(self, bar):
        def update():
            try:
                bar.stop()
                bar.config(mode="indeterminate", value=0)
                label = self.progress_labels.get(bar)
                if _uses_grid(bar):
                    bar.grid_remove()
                    if label is not None:
                        label.grid_remove()
                else:
                    bar.pack_forget()
                    if label is not None:
                        label.pack_forget()
            except Exception:
                LOGGER.debug("Progress teardown failed", exc_info=True)
        self._ui(update)

    def _browse(self, var):
        f = filedialog.askopenfilename(filetypes=audio_filetypes())
        if f:
            var.set(f)

    def _pick_input(self):
        f = filedialog.askopenfilename(filetypes=audio_filetypes())
        if f:
            self.input_path.set(f)
            self.output_path.set(os.path.splitext(f)[0] + "_restored.wav")

    def _pick_output(self):
        f = filedialog.asksaveasfilename(defaultextension=".wav", filetypes=[("WAV", "*.wav")])
        if f:
            self.output_path.set(f)

    # ── Построение интерфейса ──────────────────
    # The window used to carry nine flat tabs, each ~212 px wide on a 1914 px
    # screen. That is a warehouse, not navigation: the row was wider than any
    # single workflow and nothing said which tab belonged to which job. The
    # pages are unchanged - only grouped into four places a person actually
    # looks, plus system settings. Self.PAGES keeps the flat order the rest of
    # the code refers to by index.
    PAGES = [
        # (frame attribute, tab title, builder, group label)
        ("restore_frame", "🧹 Восстановление", "restore", "🛠 Обработка"),
        ("enhance_frame", "✨ Улучшение", "enhance", "🛠 Обработка"),
        ("auto_master_frame", "🎚 Автомастеринг", "auto_master", "🛠 Обработка"),
        # Order matches the old flat row exactly: settings written before the
        # regrouping stored an int here, and _restore_active_page translates it
        # through this list. Swapping two entries would silently reopen the
        # wrong page for anyone with an older settings file.
        ("player_frame", "🎧 Плеер A/B", "player", "🎧 Прослушивание"),
        ("ai_frame", "🤖 AI Стемы", "ai", "🎧 Прослушивание"),
        ("mix_frame", "🎛 Сведение", "mix", "🎧 Прослушивание"),
        ("analyze_frame", "🔍 Анализ", "analyze", "🔬 Инструменты"),
        ("ad_frame", "✨ Постобработка (антидетект)", "antidetect", "🔬 Инструменты"),
        ("system_frame", "🧪 Система", "system", "⚙ Система"),
    ]

    GROUPS = [
        ("🛠 Обработка", ("restore", "enhance", "auto_master")),
        ("🎧 Прослушивание", ("player", "ai", "mix")),
        ("🔬 Инструменты", ("analyze", "antidetect")),
        ("⚙ Система", ("system",)),
    ]

    def _build_ui(self):
        # Row 0: the menu bar (built by _rebuild_menubar right after this).
        # Row 1: the pages. Row 2: the action bar. The menu is placed first
        # only in the grid sense - the widget itself is created afterwards,
        # which is fine because a row can be configured before it has children.
        self.root.grid_rowconfigure(0, weight=0)
        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_columnconfigure(0, weight=1)
        self._menu_bar = None
        self._menu_refresh_pending = False

        # A plain ttk.Notebook: the tabs are the four groups. The subtle
        # theming makes the selected tab a raised surface rather than a
        # saturated blue block, so the content below stays the loudest thing.
        nb = ttk.Notebook(self.root)
        nb.grid(row=1, column=0, sticky="nsew", padx=0, pady=0)
        self.notebook = nb

        builders = {
            "restore": self._tab_restore,
            "enhance": self._tab_enhance,
            "auto_master": self._tab_auto_master,
            "player": self._tab_player,
            "ai": self._tab_ai,
            "mix": self._tab_mix,
            "analyze": self._tab_analyze,
            "antidetect": self._tab_antidetect,
            "system": self._tab_system,
        }
        attr_for = {page[2]: page[0] for page in self.PAGES}
        title_for = {page[2]: page[1] for page in self.PAGES}

        self._subbooks = {}
        self._page_frames = {}
        self._page_scroll = {}
        # The menu offers only what the open page can do, so it has to follow
        # the tabs. <<NotebookTabChanged>> fires for both the group row and
        # the sub-row, so one binding on the root covers every switch.
        try:
            self.root.bind("<<NotebookTabChanged>>", self._on_tab_changed, add="+")
        except Exception:
            LOGGER.debug("Tab-change binding unavailable", exc_info=True)
        for group_title, keys in self.GROUPS:
            outer = ttk.Frame(nb)
            nb.add(outer, text=group_title)
            if len(keys) == 1:
                # A one-page group puts the page straight into the tab, so it
                # has to be placed before its children are built. Placing it
                # afterwards (as an earlier version did) still "works" in Tk,
                # but the page built its widgets against an unmapped parent and
                # inherited a zero-sized geometry for the first paint.
                host = outer
                sub = None
            else:
                host = ttk.Notebook(outer)
                host.pack(fill=tk.BOTH, expand=True, padx=12, pady=(10, 0))
                sub = host
            for key in keys:
                # Every page of a group maps to its notebook, not just the
                # first one: _current_page asks for the page's group and has to
                # find the sub-notebook from any page name in it.
                self._subbooks[key] = sub
            for key in keys:
                # The tab holds a scrollable canvas; the builders draw into
                # the canvas' inner frame, so every page gets vertical scroll
                # without changing what a builder sees.
                tab = ttk.Frame(host)
                if sub is not None:
                    sub.add(tab, text=title_for[key])
                else:
                    tab.pack(fill=tk.BOTH, expand=True, padx=12,
                             pady=(10, 0))
                page = _ScrollablePage(tab, Theme.BG)
                frame = page.inner
                setattr(self, attr_for[key], frame)
                self._page_frames[key] = frame
                self._page_scroll[key] = page
                builders[key]()

        # ── Action bar: the primary action never scrolls away ──
        self.action_bar = ttk.Frame(self.root, style="ActionBar.TFrame")
        self.action_bar.grid(row=2, column=0, sticky="ew")
        self.action_bar.columnconfigure(0, weight=1)

        status_holder = ttk.Frame(self.action_bar, style="ActionBar.TFrame")
        status_holder.grid(row=0, column=0, sticky="w", padx=14, pady=8)
        self.status_bar = ttk.Label(status_holder, text="●●●  Готов к работе",
                                    style="Status.TLabel", anchor=tk.W)
        self.status_bar.pack(anchor="w")

        buttons = ttk.Frame(self.action_bar, style="ActionBar.TFrame")
        buttons.grid(row=0, column=1, sticky="e", padx=14, pady=8)
        self.stop_btn = ttk.Button(buttons, text="⏹  Остановить",
                                   style="Stop.TButton",
                                   command=self._cancel_current_task)
        self.stop_btn.pack(side=tk.LEFT, padx=(0, 8))
        self.stop_btn.state(["disabled"])
        self.reset_btn = ttk.Button(buttons, text="Сбросить",
                                    style="Ghost.TButton",
                                    command=self._reset_current_tab)
        self.reset_btn.pack(side=tk.LEFT, padx=(0, 8))
        self.run_btn = ttk.Button(buttons, text="▶  Запустить",
                                  style="Primary.TButton",
                                  command=self._run_current_tab)
        self.run_btn.pack(side=tk.LEFT)

        # A one-pixel rule separates the bar from the pages; it sits at the
        # top edge of the action bar row.
        sep = ttk.Frame(self.root, style="ActionBar.TFrame", height=1)
        sep.grid(row=2, column=0, sticky="new")

    # ═══════════════════════════════════════════
    #  TAB 1 — ВОССТАНОВЛЕНИЕ
    # ═══════════════════════════════════════════
    def _tab_restore(self):
        # A grid, not a stack of packs. With pack, the content stayed glued to
        # the top and left 62% of the window empty below it, which reads as
        # "the page ended" rather than "there is room". Here row 4 absorbs the
        # slack, so the parameters card grows and the progress area sits at the
        # bottom of the page instead of hovering in the middle of it.
        c = ttk.Frame(self.restore_frame, padding=(18, 14, 18, 12))
        c.pack(fill=tk.BOTH, expand=True)
        c.columnconfigure(0, weight=1)
        c.rowconfigure(4, weight=1)

        ttk.Label(c, text="Восстановление аудио",
                  style="Header.TLabel").grid(row=0, column=0, sticky=tk.W)
        ttk.Label(c, text="Шумоподавление, noise gate и ослабление резких верхних частот",
                  style="Sub.TLabel").grid(row=1, column=0, sticky=tk.W,
                                           pady=(2, 14))

        # A preset is the first decision, so it comes before the file fields:
        # "what am I doing" then "to which file". Each block owns its own row:
        # both used to default to row 2 and landed on top of each other, which
        # is why the preset chips were not visible in the first real screenshot.
        self._build_preset_picker(c, "restore", self._preset_vars("restore"),
                                  layout="grid", row=2)

        # Файлы
        self._build_file_picker(c, layout="grid", row=3)

        # Параметры
        pf = ttk.LabelFrame(c, text="  ⚙  Параметры обработки  ", padding=12)
        pf.grid(row=4, column=0, sticky=tk.NSEW, pady=(0, 10))
        pf.columnconfigure(1, weight=1)

        cb1 = ttk.Checkbutton(pf, text="Шумоподавление", variable=self.noise_reduction)
        cb1.grid(row=0, columnspan=4, sticky=tk.W, pady=3)
        ToolTip(
            cb1,
            "Строит профиль шума по тихим участкам записи и подавляет его спектрально.\n"
            "Если в записи нет пауз (плотная музыка), обработка сознательно пропускается:\n"
            "без профиля она ухудшает звук.",
        )

        self._slider_row(pf, 1, "Сила:", self.noise_prop, 0, 1,
                         "Глубина подавления оценённого шума (до −40 дБ):\n"
                         "0.3 = осторожно, паузы тише на ~10 дБ\n"
                         "0.6 = по умолчанию, паузы тише на ~16 дБ\n"
                         "1.0 = максимум, паузы тише на ~20 дБ")

        cb2 = ttk.Checkbutton(pf, text="Noise Gate", variable=self.gate_enabled)
        cb2.grid(row=2, columnspan=4, sticky=tk.W, pady=3)
        ToolTip(cb2, "Заглушает тишину между звуками")

        gate_threshold_scale = self._slider_row(
            pf, 3, "Порог (дБ):", self.gate_threshold, -80, -10,
            "Ниже порог — мягче: -70 дБ\n-50 дБ — средне, -30 дБ — агрессивно")

        # Presets have always written gate_ratio (2..5 depending on the preset)
        # and the restorer has always used it, but the tab never showed it, so
        # picking a preset silently changed a value the user could not see or
        # change back. It is on screen now.
        gate_ratio_scale = self._slider_row(
            pf, 4, "Глубина гейта:", self.gate_ratio, 1, 10,
            "Насколько сильно тихие места уходят вниз после порога:\n"
            "1 = гейт выключен по факту, 4–5 = уверенно режет паузы")

        # Both gate sliders do nothing while the gate is off, so they follow the
        # checkbox instead of inviting the user to move a dead control.
        def _sync_gate_state(*_a):
            state = tk.NORMAL if self.gate_enabled.get() else tk.DISABLED
            for scale in (gate_threshold_scale, gate_ratio_scale):
                scale.configure(state=state)

        self.gate_enabled.trace_add("write", _sync_gate_state)
        _sync_gate_state()

        cb3 = ttk.Checkbutton(pf, text="Статическое ослабление сибилянтов", variable=self.deesser)
        cb3.grid(row=5, columnspan=4, sticky=tk.W, pady=3)
        ToolTip(cb3, "Постоянный срез около 7 кГц на 4 дБ; сибилянты динамически не обнаруживаются.")

        # Подсказка
        ttk.Label(c, text="💡 Для яркости: шумоподавление ≤0.4, Gate ≥ -65 дБ",
                  style="Hint.TLabel").grid(row=5, column=0, sticky=tk.W,
                                            pady=(0, 8))

        # The primary action lives in the window's action bar, so there is no
        # second "Запустить" here competing with it. ``restore_btn`` is still
        # created because workers disable it while a run is in flight; it sits
        # next to the progress bar and stays hidden until needed.
        runner = ttk.Frame(c)
        runner.grid(row=6, column=0, sticky=tk.EW)
        self.restore_btn = ttk.Button(runner, text="🚀  Запустить восстановление",
                                      style="Primary.TButton",
                                      command=self._do_restore, width=28)
        # Workers call restore_btn.config(state=...) so the widget has to
        # exist; it does not have to be seen. grid_remove keeps it unmanaged
        # (Tk remembers the options) and a stray config() on a hidden widget
        # is a no-op instead of an error.
        self.restore_btn.grid_remove()
        self.restore_pb = ttk.Progressbar(runner, mode="indeterminate")
        self.progress_labels[self.restore_pb] = ttk.Label(runner, text="",
                                                          style="Hint.TLabel")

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
        return sl

    def _build_file_picker(self, parent, title="  📁  Файлы  ",
                           layout="pack", row=2):
        """Input/output selector shared by the restore and enhance tabs.

        Enhancement used to read the paths set on the restoration tab without
        showing them anywhere, so pressing "Сохранить с улучшением" could
        silently process a file the user had chosen on another tab. Both tabs
        now display the very same variables.

        ``layout`` says which geometry manager ``parent`` already uses; a
        container cannot mix pack and grid, and the restoration page is a grid
        while the enhancement page still packs.
        """
        ff = ttk.LabelFrame(parent, text=title, padding=12)
        if layout == "grid":
            ff.grid(row=row, column=0, sticky=tk.EW, pady=(0, 10))
        else:
            ff.pack(fill=tk.X, pady=(0, 10))
        ff.columnconfigure(1, weight=1)
        formats = ", ".join(ext.replace("*.", "").upper()
                            for ext in AUDIO_EXTENSIONS)
        for index, (label, var, command, tip) in enumerate([
            ("Вход:", self.input_path, self._pick_input,
             f"Исходный файл ({formats})"),
            ("Выход:", self.output_path, self._pick_output,
             "Результат WAV 24-bit с TPDF-дизерингом"),
        ]):
            lbl = ttk.Label(ff, text=label, width=9)
            lbl.grid(row=index, column=0, sticky=tk.W, pady=5)
            ToolTip(lbl, tip)
            entry = ttk.Entry(ff, textvariable=var)
            entry.grid(row=index, column=1, padx=8, sticky=tk.EW)
            ToolTip(entry, tip)
            # The button used to be created inside the ToolTip call and never
            # placed, so both tabs showed a text field with no way to open a
            # file dialog: the buttons existed but occupied no space.
            browse = ttk.Button(ff, text="Обзор…", style="Ghost.TButton",
                                command=command)
            browse.grid(row=index, column=2, padx=(0, 0))
            ToolTip(browse, tip)
        return ff

    # ═══════════════════════════════════════════
    #  TAB 2 — УЛУЧШЕНИЕ (REALTIME EQ)
    # ═══════════════════════════════════════════
    def _tab_enhance(self):
        c = ttk.Frame(self.enhance_frame, padding=(18, 14, 18, 12))
        c.pack(fill=tk.BOTH, expand=True)
        c.columnconfigure(0, weight=1)

        ttk.Label(c, text="Улучшение (Realtime EQ)",
                  style="Header.TLabel").pack(anchor=tk.W)
        ttk.Label(c, text="Двигайте ползунки — звук обновляется автоматически при воспроизведении",
                  style="Sub.TLabel").pack(anchor=tk.W, pady=(0, 10))

        self._build_file_picker(c)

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
                ("Выходной gain (дБ)", self.output_gain_db, -6.0, 6.0,
                 "Изменяет уровень сигнала; не добавляет гармоники."),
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

        # The enhancement tab manages children with grid, so the preset block
        # must be added the same way.
        self._build_preset_picker(
            main, "enhance", self._preset_vars("enhance"),
            layout="grid", row=1).grid(row=1, column=0, columnspan=2,
                                       sticky="ew", pady=(8, 0))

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
                                      style="Primary.TButton",
                                      command=self._do_enhance, width=28)
        self.enhance_btn.pack(side=tk.LEFT, padx=4)
        ToolTip(self.enhance_btn,
                "Применить настройки EQ и сохранить в файл, указанный в поле "
                "«Выход» выше")
        self.enhance_pb = ttk.Progressbar(c, mode="indeterminate")
        self.progress_labels[self.enhance_pb] = ttk.Label(c, text="",
                                                          style="Hint.TLabel")

        self._tick_rteq()

    def _tab_auto_master(self):
        c = ttk.Frame(self.auto_master_frame, padding=(18, 14, 18, 12))
        c.pack(fill=tk.BOTH, expand=True)
        c.columnconfigure(1, weight=1)

        ttk.Label(c, text="Автомастеринг музыки",
                  style="Header.TLabel").grid(row=0, column=0, columnspan=4,
                                               sticky=tk.W)
        ttk.Label(
            c,
            text="Один запуск: измерение LUFS → безопасная нормализация уровня → проверка true peak.",
            style="Sub.TLabel",
            wraplength=900,
        ).grid(row=1, column=0, columnspan=4, sticky=tk.W, pady=(2, 12))

        files = ttk.LabelFrame(c, text="  Файлы  ", padding=10)
        files.grid(row=2, column=0, columnspan=4, sticky="ew", pady=6)
        files.columnconfigure(1, weight=1)
        ttk.Label(files, text="Источник:", width=12).grid(row=0, column=0, sticky=tk.W, pady=4)
        ttk.Entry(files, textvariable=self.auto_master_input).grid(
            row=0, column=1, sticky="ew", padx=6, pady=4
        )
        ttk.Button(files, text="Обзор…", command=self._browse_auto_master_input).grid(
            row=0, column=2, padx=4, pady=4
        )
        ttk.Button(files, text="Из приложения", command=self._use_app_audio).grid(
            row=0, column=3, padx=4, pady=4
        )

        ttk.Label(files, text="Результат:", width=12).grid(row=1, column=0, sticky=tk.W, pady=4)
        ttk.Entry(files, textvariable=self.auto_master_output).grid(
            row=1, column=1, sticky="ew", padx=6, pady=4
        )
        ttk.Button(files, text="Сохранить как…", command=self._choose_auto_master_output).grid(
            row=1, column=2, columnspan=2, sticky=tk.W, padx=4, pady=4
        )

        targets = ttk.LabelFrame(c, text="  Цели  ", padding=10)
        targets.grid(row=3, column=0, columnspan=4, sticky="ew", pady=8)
        ttk.Label(targets, text="Целевая интегральная громкость:").grid(
            row=0, column=0, sticky=tk.W, padx=(4, 12), pady=4
        )
        ttk.Spinbox(
            targets, from_=-36.0, to=-6.0, increment=0.5, width=8,
            textvariable=self.auto_master_target_lufs,
        ).grid(row=0, column=1, sticky=tk.W, pady=4)
        ttk.Label(targets, text="LUFS").grid(row=0, column=2, sticky=tk.W, padx=(4, 20))
        ttk.Label(targets, text="Потолок true peak:").grid(
            row=1, column=0, sticky=tk.W, padx=(4, 12), pady=4
        )
        ttk.Spinbox(
            targets, from_=-6.0, to=-0.1, increment=0.1, width=8,
            textvariable=self.auto_master_true_peak,
        ).grid(row=1, column=1, sticky=tk.W, pady=4)
        ttk.Label(targets, text="dBTP (оценка 4×)").grid(
            row=1, column=2, sticky=tk.W, padx=(4, 20)
        )
        ttk.Label(
            targets,
            text="Стартовый пресет: −14 LUFS / −1 dBTP. Цель можно изменить; это не универсальный мастер для любого жанра.",
            style="Hint.TLabel",
            wraplength=760,
        ).grid(row=2, column=0, columnspan=4, sticky=tk.W, padx=4, pady=(6, 2))

        ttk.Label(
            c,
            text="Автоматический режим пока меняет только общий уровень: не добавляет EQ, компрессию или реверб, чтобы не угадывать тембр и динамику музыки.",
            style="Sub.TLabel",
            wraplength=900,
        ).grid(row=4, column=0, columnspan=4, sticky=tk.W, pady=(4, 8))

        controls = ttk.Frame(c)
        controls.grid(row=5, column=0, columnspan=4, sticky=tk.W, pady=6)
        self.auto_master_btn = ttk.Button(
            controls, text="🎚  Улучшить автоматически", command=self._do_auto_master,
            width=28, style="Primary.TButton",
        )
        self.auto_master_btn.pack(side=tk.LEFT, padx=(0, 8))
        self.auto_master_ab_btn = ttk.Button(
            controls, text="Открыть A/B-сравнение", command=self._open_auto_master_ab,
            state=tk.DISABLED,
        )
        self.auto_master_ab_btn.pack(side=tk.LEFT)
        self.auto_master_pb = ttk.Progressbar(c, mode="indeterminate")
        self.auto_master_pb.grid(row=6, column=0, columnspan=4, sticky="ew", pady=4)
        self.auto_master_pb.grid_remove()

        ttk.Label(c, text="Отчёт измерений", style="Header.TLabel").grid(
            row=7, column=0, columnspan=4, sticky=tk.W, pady=(10, 4)
        )
        self.auto_master_report, report_bar = _dark_log(
            c, height=16, wrap=tk.WORD, font=("Consolas", 10),
            bg=Theme.BG2, fg=Theme.FG, insertbackground=Theme.FG,
            selectbackground=Theme.ACCENT, relief="flat", state=tk.DISABLED,
            borderwidth=0,
        )
        self.auto_master_report.grid(row=8, column=0, columnspan=3, sticky="nsew")
        report_bar.grid(row=8, column=3, sticky="ns")
        c.rowconfigure(8, weight=1)

    def _browse_auto_master_input(self):
        path = filedialog.askopenfilename(filetypes=audio_filetypes())
        if path:
            self.auto_master_input.set(path)
            self.auto_master_output.set(os.path.splitext(path)[0] + "_mastered.wav")
            self.auto_master_ab_btn.config(state=tk.DISABLED)

    def _choose_auto_master_output(self):
        source = self.auto_master_input.get().strip()
        initial = os.path.splitext(source)[0] + "_mastered.wav" if source else "mastered.wav"
        path = filedialog.asksaveasfilename(
            defaultextension=".wav", initialfile=os.path.basename(initial),
            initialdir=os.path.dirname(initial) or None,
            filetypes=[("24-bit WAV", "*.wav")],
        )
        if path:
            self.auto_master_output.set(path)

    def _use_app_audio(self):
        candidates = (
            self.output_path.get(),
            self.input_path.get(),
            self.analyze_path.get(),
        )
        source = next((path for path in candidates if path and os.path.isfile(path)), "")
        if not source:
            messagebox.showinfo("Автомастеринг", "Сначала загрузите аудио в одну из вкладок приложения.")
            return
        self.auto_master_input.set(source)
        self.auto_master_output.set(os.path.splitext(source)[0] + "_mastered.wav")
        self.auto_master_ab_btn.config(state=tk.DISABLED)

    def _show_auto_master_progress(self):
        self.auto_master_pb.grid()
        self.auto_master_pb.start(12)

    def _hide_auto_master_progress(self):
        self.auto_master_pb.stop()
        self.auto_master_pb.grid_remove()

    def _do_auto_master(self):
        source = self.auto_master_input.get().strip()
        if not source or not os.path.isfile(source):
            messagebox.showwarning("Автомастеринг", "Выберите существующий музыкальный файл.")
            return
        try:
            target_lufs = float(self.auto_master_target_lufs.get())
            true_peak_ceiling = float(self.auto_master_true_peak.get())
        except (tk.TclError, TypeError, ValueError):
            messagebox.showwarning("Автомастеринг", "Проверьте значения LUFS и true peak.")
            return

        output = self.auto_master_output.get().strip()
        if not output:
            output = os.path.splitext(source)[0] + "_mastered.wav"
            self.auto_master_output.set(output)
        if os.path.abspath(source) == os.path.abspath(output):
            messagebox.showwarning("Автомастеринг", "Результат должен быть отдельным файлом; источник не перезаписывается.")
            return
        if not output.lower().endswith(".wav"):
            messagebox.showwarning("Автомастеринг", "Для мастера выберите WAV-файл.")
            return
        if os.path.exists(output) and not messagebox.askyesno(
                "Перезаписать файл?", f"Файл уже существует:\n{output}\n\nЗаменить его?"):
            return
        if not self._begin_task("auto_master"):
            return

        self.auto_master_btn.config(state=tk.DISABLED)
        self.auto_master_ab_btn.config(state=tk.DISABLED)
        self._show_auto_master_progress()
        self._status("Измеряю громкость и создаю WAV-мастер…", Theme.ACCENT_TEXT)
        threading.Thread(
            target=self._t_auto_master,
            args=(source, output, target_lufs, true_peak_ceiling),
            daemon=True,
        ).start()

    def _t_auto_master(self, source, output, target_lufs, true_peak_ceiling):
        try:
            result = auto_master(
                source, output, target_lufs=target_lufs,
                true_peak_ceiling_dbtp=true_peak_ceiling,
            )
            self._ui(self._show_auto_master_result, result, source, output)
            self._status("Автомастеринг завершён ✓", Theme.SUCCESS)
        except Exception as exc:
            LOGGER.exception("Automatic music mastering failed")
            self._ui(self._show_auto_master_error, str(exc))
            self._status(f"Автомастеринг: {exc}", Theme.DANGER)
        finally:
            self._end_task("auto_master")
            self._ui(self._hide_auto_master_progress)
            self._ui(self.auto_master_btn.config, state=tk.NORMAL)

    def _show_auto_master_error(self, message):
        self.auto_master_report.configure(state=tk.NORMAL)
        self.auto_master_report.delete("1.0", tk.END)
        self.auto_master_report.insert("1.0", f"Обработка не завершена.\n{message}")
        self.auto_master_report.configure(state=tk.DISABLED)

    def _show_auto_master_result(self, result, source, output):
        if result.true_peak_limited and not result.target_reached:
            target_message = "Цель LUFS ограничена потолком true peak; сохранён более тихий безопасный уровень."
        elif result.target_reached:
            target_message = "Целевой уровень достигнут в пределах допуска измерения."
        else:
            target_message = "Измеренный выходной LUFS немного отличается от цели; проверьте файл на слух."

        report = "\n".join([
            "АВТОМАСТЕРИНГ МУЗЫКИ — ОТЧЁТ",
            "=" * 38,
            f"Источник: {source}",
            f"Результат: {output}",
            f"Формат: WAV PCM 24-bit | {result.sample_rate} Hz | {result.channels} ch | {result.duration:.2f} s",
            "",
            f"Integrated loudness: {result.input_lufs:.2f} → {result.output_lufs:.2f} LUFS",
            f"Цель: {result.target_lufs:.1f} LUFS — {target_message}",
            f"Sample peak: {result.input_sample_peak_dbfs:.2f} → {result.output_sample_peak_dbfs:.2f} dBFS",
            f"True peak (4×): {result.input_true_peak_dbtp:.2f} → {result.output_true_peak_dbtp:.2f} dBTP",
            f"Потолок true peak: {result.true_peak_ceiling_dbtp:.1f} dBTP "
            f"(запас {result.true_peak_safety_margin_db:.1f} dB)",
            f"Изменение уровня: {result.applied_gain_db:+.2f} dB",
            "",
            "Обработка: нормализация общего уровня. Автоматические EQ/компрессия/реверб не применялись.",
        ])
        self.auto_master_report.configure(state=tk.NORMAL)
        self.auto_master_report.delete("1.0", tk.END)
        self.auto_master_report.insert("1.0", report)
        self.auto_master_report.configure(state=tk.DISABLED)
        self.player_orig_var.set(source)
        self.player_proc_var.set(output)
        self.auto_master_ab_btn.config(state=tk.NORMAL)

    def _open_auto_master_ab(self):
        source = self.player_orig_var.get()
        output = self.player_proc_var.get()
        if not (source and output and os.path.isfile(source) and os.path.isfile(output)):
            messagebox.showinfo("A/B-сравнение", "Сначала создайте автомастер-файл.")
            return
        self.notebook.select(self.player_frame)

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
                         (self.compressor_ratio, 3), (self.output_gain_db, 0.0),
                         (self.reverb_wet, 0), (self.reverb_room_size, 0.3),
                         (self.limiter_threshold, -0.5)]:
            var.set(val)
        self._status("Настройки сброшены", Theme.FG_DIM)

    def _reset_restore(self):
        """Return the restoration tab to factory values (Ctrl+Z)."""
        for var, key in [
            (self.noise_reduction, "noise_reduction"),
            (self.noise_prop, "noise_prop"),
            (self.gate_enabled, "gate_enabled"),
            (self.gate_threshold, "gate_threshold"),
            (self.gate_ratio, "gate_ratio"),
            (self.deesser, "deesser"),
        ]:
            var.set(DEFAULTS[key])
        self._status("Восстановление: настройки сброшены", Theme.FG_DIM)

    def _get_eq_settings(self):
        # The preview has to render the same chain as the export, so the
        # restoration tab controls travel with the EQ ones.
        return {
            "eq_bass_gain": self.eq_bass_gain.get(),
            "eq_mid_gain": self.eq_mid_gain.get(),
            "eq_high_gain": self.eq_high_gain.get(),
            "compressor_threshold": self.compressor_threshold.get(),
            "compressor_ratio": self.compressor_ratio.get(),
            "output_gain_db": self.output_gain_db.get(),
            "reverb_wet": self.reverb_wet.get(),
            "reverb_room_size": self.reverb_room_size.get(),
            "limiter_threshold": self.limiter_threshold.get(),
            "noise_reduction": self.noise_reduction.get(),
            "noise_prop": self.noise_prop.get(),
            "gate_enabled": self.gate_enabled.get(),
            "gate_threshold": self.gate_threshold.get(),
            "gate_ratio": self.gate_ratio.get(),
            "gate_attack": 5.0,
            "gate_release": 200.0,
            "deesser": self.deesser.get(),
        }

    # ── Realtime EQ controls ──
    def _rteq_load(self, on_loaded=None):
        if self._rteq_loading:
            if on_loaded:
                self._rteq_load_callbacks.append(on_loaded)
            return
        auto = self.output_path.get() or self.input_path.get()
        path = auto if auto and os.path.exists(auto) else None
        if not path:
            path = filedialog.askopenfilename(filetypes=audio_filetypes())
        if not path or not os.path.exists(path):
            return
        reason = self._unsupported_reason(path)
        if reason:
            messagebox.showerror("Формат не поддерживается", reason)
            return

        self._rteq_loading = True
        self._rteq_load_callbacks = [on_loaded] if on_loaded else []
        self.rteq_file_lbl.config(text=f"⏳ {os.path.basename(path)}")
        self._status("Загрузка аудио для превью…", Theme.ACCENT_TEXT)
        threading.Thread(target=self._rteq_load_bg, args=(path,), daemon=True).start()

    def _rteq_load_bg(self, path):
        error = None
        try:
            self._rteq.load(path)
        except Exception as exc:
            error = exc
        self._ui(self._rteq_load_complete, path, error)

    def _rteq_load_complete(self, path, error):
        self._rteq_loading = False
        if error:
            self.rteq_file_lbl.config(text="Файл не загружен")
            self._status(f"Ошибка загрузки: {error}", Theme.DANGER)
            self._rteq_load_callbacks = []
            return

        self.rteq_file_lbl.config(text=f"✓ {os.path.basename(path)}")
        self.rteq_t2.config(text=self._fmt(self._rteq.duration))
        self._status(f"Загружен: {os.path.basename(path)}", Theme.SUCCESS)
        callbacks, self._rteq_load_callbacks = self._rteq_load_callbacks, []
        for callback in callbacks:
            callback()

    def _rteq_play(self):
        if PLAYER != "pygame":
            messagebox.showwarning(
                "Live Preview",
                "Для Live Preview нужны pygame-ce и доступное аудиоустройство.",
            )
            return
        if not self._rteq.loaded:
            self._rteq_load(on_loaded=self._rteq_play)
            return
        self._start_rteq_render(0.0)

    def _rteq_refresh(self):
        """Перерендер с текущей позицией."""
        if not self._rteq.loaded:
            self._rteq_load(on_loaded=self._rteq_refresh)
            return
        self._start_rteq_render(self._rteq_position)

    def _start_rteq_render(self, start_pos):
        if PLAYER != "pygame":
            messagebox.showwarning(
                "Live Preview",
                "Для Live Preview нужны pygame-ce и доступное аудиоустройство.",
            )
            return
        generation = self._invalidate_playback()
        request_id = self._rteq_request_id
        self._ui(self.play_lbl.config, text="")
        self._ui(self.mix_lbl.config, text="")
        self._ui(self.rteq_status.config, text="")
        settings = self._get_eq_settings()
        threading.Thread(
            target=self._rteq_render_play,
            args=(settings, start_pos, request_id, generation),
            daemon=True,
        ).start()

    def _rteq_render_play(self, settings, start_pos, request_id, generation):
        def is_current():
            return (request_id == self._rteq_request_id
                    and self._playback_is_current(generation))

        def set_status(text):
            self._ui(lambda: self.rteq_status.config(text=text)
                     if is_current() else None)

        try:
            if not is_current():
                return
            set_status("⏳ Рендер…")
            path = self._rteq.render(settings)
            if not path or not is_current():
                return
            if PLAYER != "pygame":
                raise RuntimeError("Для Live Preview нужен pygame-ce и доступное аудиоустройство")

            with self._playback_lock:
                if (request_id != self._rteq_request_id
                        or generation != self._playback_generation
                        or self._closing):
                    return
                self._rteq_play_id = request_id
                self._rteq_playing = True
                self._rteq_offset = start_pos
                self._rteq_start = _time.time()
            if not self._start_pygame_playback(path, generation, start_pos):
                return
            set_status("▶ Играет")
            if is_current():
                self._status("Превью воспроизводится", Theme.SUCCESS)

            while (is_current()
                   and self._rteq_playing
                   and self._rteq_play_id == request_id
                   and self._pygame_playback_busy(generation)):
                _time.sleep(0.05)
            self._stop_pygame_playback_if_current(generation)
        except Exception as e:
            if is_current():
                self._status(f"Ошибка: {e}", Theme.DANGER)
        finally:
            with self._playback_lock:
                should_clear = (
                    request_id == self._rteq_request_id
                    and generation == self._playback_generation
                    and not self._closing
                )
                if should_clear:
                    self._rteq_playing = False
            if should_clear:
                set_status("")

    def _rteq_stop(self):
        self._invalidate_playback()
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
                with self._playback_lock:
                    pygame.mixer.music.set_pos(target)
                self.rteq_t1.config(text=self._fmt(target))
            except Exception:
                pass

    # ═══════════════════════════════════════════
    #  TAB 3 — ПЛЕЕР A/B
    # ═══════════════════════════════════════════
    def _tab_player(self):
        c = ttk.Frame(self.player_frame, padding=(18, 14, 18, 12))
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
            # "pip install pygame-ce" tells the user what to type, not what is
            # wrong. Name the consequence first, the package second.
            ttk.Label(c, text="Воспроизведение недоступно: не установлен "
                             "движок звука (pygame-ce). Файлы можно "
                             "обрабатывать без него.",
                      style="Hint.TLabel", wraplength=640,
                      justify=tk.LEFT).pack(pady=(4, 0))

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
            ttk.Label(c, text="Сравнение волн и спектров недоступно: "
                             "не установлен matplotlib — числовые оценки "
                             "ниже работают без него.",
                      style="Hint.TLabel", wraplength=640,
                      justify=tk.LEFT).pack(pady=(4, 0))

        # Оценки
        score_f = ttk.LabelFrame(c, text="  📈  Оценка изменений  ", padding=10)
        score_f.pack(fill=tk.X, pady=6)
        self.score_labels = {}
        for i, (key, name, tip) in enumerate([
            ("brightness", "ВЧ яркость", "Энергия выше 5 кГц"),
            ("body", "СЧ тело", "Энергия 250-5000 Гц"),
            ("bass", "НЧ бас", "Энергия 40-250 Гц"),
            ("loudness", "Уровень RMS", "Разница RMS по каналам в dB; это не LUFS"),
            ("dynamics", "LRA", "Разница EBU Loudness Range; н/д для коротких файлов"),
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
        widget = cv.get_tk_widget()
        widget.pack(fill=tk.BOTH, expand=True)
        # Matplotlib embeds its own canvas, so the wheel events never reach the
        # Tk shortcuts. Bind them on the canvas widget and redraw just the plot.
        widget.bind("<Control-MouseWheel>", self._zoom_plot)
        widget.bind("<Control-Button-4>", lambda e: self._zoom_plot(e, +1))
        widget.bind("<Control-Button-5>", lambda e: self._zoom_plot(e, -1))
        self._canvas = cv
        self._plot_zoom = 1.0

    def _zoom_plot(self, event=None, direction=0):
        """Zoom both plots horizontally with Ctrl+wheel.

        Long recordings make the waveform unreadable; the alternative was
        exporting the PNG and zooming elsewhere. The zoom is a pure redraw of
        the stored data, so it never re-runs the analysis.
        """
        if not HAS_MPL or not hasattr(self, "ax_w"):
            return "break"
        if direction == 0:
            delta = getattr(event, "delta", 0)
            # Windows reports multiples of 120, X11 reports +-1.
            direction = 1 if delta > 0 else (-1 if delta < 0 else 0)
        if direction == 0:
            return "break"

        # Wheel up means "closer": the visible span shrinks, and the zoom level
        # (span relative to the full view) grows. Past the full view there is
        # nothing left to show, so zooming out at 1.0 must do nothing at all
        # instead of pushing the axes outside the data.
        current = getattr(self, "_plot_zoom", 1.0)
        factor = 1 / 1.25 if direction > 0 else 1.25
        zoom = max(1.0, min(50.0, current / factor))
        if abs(zoom - current) < 1e-9:
            return "break"
        self._plot_zoom = zoom

        for ax in (self.ax_w, self.ax_s):
            left, right = ax.get_xlim()
            centre = (left + right) / 2
            span = (right - left) * factor
            ax.set_xlim(centre - span / 2, centre + span / 2)
        try:
            self._canvas.draw_idle()
        except Exception:
            LOGGER.debug("Plot redraw failed", exc_info=True)
        return "break"

    def _reset_plot_zoom(self):
        """Return the plots to the full view (Ctrl+0)."""
        if not HAS_MPL or not hasattr(self, "ax_w"):
            self._status("График ещё не построен", Theme.WARN)
            return
        self._plot_zoom = 1.0
        self.ax_w.autoscale()
        self.ax_s.autoscale()
        try:
            self._canvas.draw_idle()
        except Exception:
            LOGGER.debug("Plot redraw failed", exc_info=True)
        self._status("Масштаб графика сброшен", Theme.FG_DIM)

    # ═══════════════════════════════════════════
    #  TAB 4 — AI СТЕМЫ
    # ═══════════════════════════════════════════
    def _tab_ai(self):
        c = ttk.Frame(self.ai_frame, padding=(18, 14, 18, 12))
        c.pack(fill=tk.BOTH, expand=True)
        # Не импортируем torch при построении GUI: он тяжёлый, а устройство
        # определяется в фоновом потоке непосредственно перед разделением.
        dev_text = "Устройство будет определено при запуске разделения"
        dev_color = Theme.FG_DIM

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

        # Кнопки
        ai_btns = ttk.Frame(c)
        ai_btns.pack(pady=10)
        self.ai_btn = ttk.Button(ai_btns, text="🤖  Разделить трек",
                                 style="Primary.TButton",
                                 command=self._do_ai, width=20)
        self.ai_btn.pack(side=tk.LEFT, padx=4)
        ToolTip(self.ai_btn, "CPU: 5-15 мин, GPU: 1-3 мин")
        self.ai_stop_btn = ttk.Button(ai_btns, text="⏹ Отменить", width=14,
                                      command=self._cancel_ai, state=tk.DISABLED)
        self.ai_stop_btn.pack(side=tk.LEFT, padx=4)
        ToolTip(self.ai_stop_btn,
                "Остановить разделение. Недописанные стемы будут удалены.")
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

        self.ai_log, ai_log_bar = _dark_log(
            log_f, height=10, wrap=tk.WORD, font=("Consolas", 9),
            bg=Theme.BG2, fg=Theme.FG, insertbackground=Theme.FG,
            selectbackground=Theme.ACCENT, relief='flat', borderwidth=0)
        ai_log_bar.pack(side=tk.RIGHT, fill=tk.Y)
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
        c = ttk.Frame(self.mix_frame, padding=(18, 14, 18, 12))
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
            ('other', '🎹 Остальное', 'Остальные инструменты'),
            ('guitar', '🎸 Гитара', 'Отдельный стем htdemucs_6s'),
            ('piano', '🎹 Пиано', 'Отдельный стем htdemucs_6s'),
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
            ("Оригинальный", {'vocals': 1, 'drums': 1, 'bass': 1, 'other': 1, 'guitar': 1, 'piano': 1}),
            ("Усиленный бас", {'vocals': 1, 'drums': 1, 'bass': 1.8, 'other': 1, 'guitar': 1, 'piano': 1}),
            ("Караоке", {'vocals': 0, 'drums': 1, 'bass': 1, 'other': 1, 'guitar': 1, 'piano': 1}),
            ("Акцент вокал", {'vocals': 1.3, 'drums': 0.8, 'bass': 0.9, 'other': 0.7, 'guitar': 0.7, 'piano': 0.7}),
            ("Мощный микс", {'vocals': 1.1, 'drums': 1.2, 'bass': 1.5, 'other': 0.9, 'guitar': 0.9, 'piano': 0.9}),
            ("Только вокал", {'vocals': 1, 'drums': 0, 'bass': 0, 'other': 0, 'guitar': 0, 'piano': 0}),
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
        ttk.Button(bf, text="💾 Сохранить", width=16, style="Primary.TButton",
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
        c = ttk.Frame(self.analyze_frame, padding=(18, 14, 18, 12))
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
                                      style="Primary.TButton",
                                      command=self._do_analyze, width=25)
        self.analyze_btn.pack(side=tk.LEFT, padx=4)
        ToolTip(self.analyze_btn, "Полный анализ: спектр, громкость,\nстерео, проблемы, рекомендации")

        self.apply_suggest_btn = ttk.Button(bf, text="✨ Применить рекомендации",
                                            command=self._apply_suggestions,
                                            width=25, state=tk.DISABLED)
        self.apply_suggest_btn.pack(side=tk.LEFT, padx=4)
        ToolTip(self.apply_suggest_btn, "Установить рекомендуемые значения\nна вкладке «Улучшение»")

        self.analyze_pb = ttk.Progressbar(c, mode="indeterminate")

        self.analysis_text, analysis_bar = _dark_log(
            c, height=28, wrap=tk.WORD, font=("Consolas", 10),
            bg=Theme.BG2, fg=Theme.FG, insertbackground=Theme.FG,
            selectbackground=Theme.ACCENT, relief='flat', borderwidth=0)
        analysis_bar.pack(side=tk.RIGHT, fill=tk.Y, pady=8)
        self.analysis_text.pack(fill=tk.BOTH, expand=True, pady=8)
        self.analysis_text.bind("<Key>", self._log_key_filter)

    # ═══════════════════════════════════════════
    #  TAB 7 — ДОПОЛНИТЕЛЬНАЯ ПОСТОБРАБОТКА
    # ═══════════════════════════════════════════
    def _tab_antidetect(self):
        c = ttk.Frame(self.ad_frame, padding=(18, 14, 18, 12))
        c.pack(fill=tk.BOTH, expand=True)

        ttk.Label(c, text="Постобработка (антидетект)",
                  style="Header.TLabel").pack(anchor=tk.W)
        ttk.Label(
            c,
            text="Мягкие эффекты и микроизменения сигнала. Они не гарантируют "
                 "какой-либо результат при проверке происхождения аудио.",
            style="Sub.TLabel",
            wraplength=850,
        ).pack(anchor=tk.W, pady=(0, 10))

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

        g1 = ttk.LabelFrame(left, text="  🧹 Экспорт  ", padding=8)
        g1.pack(fill=tk.X, pady=4)
        ttk.Label(
            g1,
            text="Результат сохраняется как новый WAV; исходные теги не переносятся.",
            wraplength=360,
        ).pack(anchor=tk.W)

        g2 = ttk.LabelFrame(left, text="  🔄 Изменение сигнала  ", padding=8)
        g2.pack(fill=tk.X, pady=4)

        cb2 = ttk.Checkbutton(g2, text="Высококачественный ресемплинг", variable=self.ad_resample)
        cb2.pack(anchor=tk.W)
        ToolTip(cb2, "Ресемплирует аудио через промежуточную частоту и обратно; может изменить сигнал.")

        cb3 = ttk.Checkbutton(g2, text="Небольшой сдвиг высоты тона", variable=self.ad_micro_pitch)
        cb3.pack(anchor=tk.W, pady=(4, 0))
        ToolTip(cb3, "Случайно сдвигает высоту в пределах заданного числа центов; эффект может быть слышен.")

        pf2 = ttk.Frame(g2)
        pf2.pack(fill=tk.X, pady=2)
        ttk.Label(pf2, text="  Центы:").pack(side=tk.LEFT)
        ttk.Scale(pf2, variable=self.ad_pitch_cents, from_=1, to=8,
                  orient=tk.HORIZONTAL, length=100).pack(side=tk.LEFT, padx=4)
        ttk.Label(pf2, textvariable=self.ad_pitch_cents, width=4,
                  style="Val.TLabel").pack(side=tk.LEFT)

        cb4 = ttk.Checkbutton(g2, text="Небольшое изменение темпа", variable=self.ad_micro_tempo)
        cb4.pack(anchor=tk.W, pady=(4, 0))
        ToolTip(cb4, "Изменяет скорость воспроизведения в пределах ±0.3%; длительность результата меняется.")

        # Правая колонка
        right = ttk.Frame(main)
        right.grid(row=0, column=1, sticky="nsew", padx=(6, 0))

        g3 = ttk.LabelFrame(right, text="  🎛 Аналоговая эмуляция  ", padding=8)
        g3.pack(fill=tk.X, pady=4)

        cb5 = ttk.Checkbutton(g3, text="Нелинейное насыщение и слабый шум", variable=self.ad_analog)
        cb5.pack(anchor=tk.W)
        ToolTip(cb5, "Добавляет мягкое нелинейное насыщение и фильтрованный шум; это не точная модель аналогового устройства.")

        wf = ttk.Frame(g3)
        wf.pack(fill=tk.X, pady=2)
        ttk.Label(wf, text="  Насыщение:").pack(side=tk.LEFT)
        ttk.Scale(wf, variable=self.ad_warmth, from_=0.1, to=0.4,
                  orient=tk.HORIZONTAL, length=100).pack(side=tk.LEFT, padx=4)
        ttk.Label(wf, textvariable=self.ad_warmth, width=4,
                  style="Val.TLabel").pack(side=tk.LEFT)

        cb6 = ttk.Checkbutton(g3, text="Добавить тихий полосовой шум", variable=self.ad_room)
        cb6.pack(anchor=tk.W, pady=(4, 0))
        ToolTip(cb6, "Добавляет независимый от сигнала шум в полосе 150–3000 Hz; используйте только при необходимости.")

        rf = ttk.Frame(g3)
        rf.pack(fill=tk.X, pady=2)
        ttk.Label(rf, text="  Уровень (дБ):").pack(side=tk.LEFT)
        ttk.Scale(rf, variable=self.ad_room_level, from_=-70, to=-50,
                  orient=tk.HORIZONTAL, length=100).pack(side=tk.LEFT, padx=4)
        ttk.Label(rf, textvariable=self.ad_room_level, width=5,
                  style="Val.TLabel").pack(side=tk.LEFT)

        g4 = ttk.LabelFrame(right, text="  🔊 Финализация  ", padding=8)
        g4.pack(fill=tk.X, pady=4)

        cb7 = ttk.Checkbutton(g4, text="Небольшая вариация стерео", variable=self.ad_stereo)
        cb7.pack(anchor=tk.W)
        ToolTip(cb7, "Для двухканального входа добавляет малую задержку и различие уровней L/R.")

        cb8 = ttk.Checkbutton(g4, text="Виниловая окраска (тонкая)", variable=self.ad_vinyl)
        cb8.pack(anchor=tk.W, pady=(4, 0))
        ToolTip(cb8, "Добавляет очень слабую амплитудную модуляцию и редкие тихие щелчки.")

        cb9 = ttk.Checkbutton(g4, text="TPDF-дитеринг для 24-bit WAV", variable=self.ad_dither)
        cb9.pack(anchor=tk.W, pady=(4, 0))
        ToolTip(cb9, "Добавляет низкоуровневый TPDF-шум перед 24-битным экспортом.")

        # Пресеты
        prf = ttk.LabelFrame(c, text="  🎯  Пресеты  ", padding=8)
        prf.pack(fill=tk.X, pady=6)

        ad_presets = [
            ("Минимальный", "Ресемплинг, питч и эффекты выключены",
             {'resample': False, 'micro_pitch': False,
              'micro_tempo': False, 'analog': False, 'room_tone': False,
              'stereo_humanize': False, 'vinyl': False, 'dither': True}),
            ("Стандартный (рекоменд.)", "Щадящая постобработка",
             {'resample': True, 'micro_pitch': True,
              'micro_tempo': False, 'analog': True, 'room_tone': True,
              'stereo_humanize': True, 'vinyl': False, 'dither': True}),
            ("Максимальный", "Все техники (мягко)",
             {'resample': True, 'micro_pitch': True,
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
        self.ad_btn = ttk.Button(bf, text="▶  Обработать",
                                 style="Primary.TButton",
                                 command=self._do_antidetect, width=25)
        self.ad_btn.pack(side=tk.LEFT, padx=4)
        ToolTip(self.ad_btn, "Применить все выбранные техники")
        self.ad_status = ttk.Label(bf, text="", style="Play.TLabel")
        self.ad_status.pack(side=tk.LEFT, padx=8)
        self.ad_pb = ttk.Progressbar(c, mode="indeterminate")

        # Лог
        self.ad_log, ad_log_bar = _dark_log(
            c, height=6, wrap=tk.WORD, font=("Consolas", 9),
            bg=Theme.BG2, fg=Theme.FG, insertbackground=Theme.FG,
            selectbackground=Theme.ACCENT, relief='flat', borderwidth=0)
        ad_log_bar.pack(side=tk.RIGHT, fill=tk.Y, pady=6)
        self.ad_log.pack(fill=tk.BOTH, expand=True, pady=6)
        self.ad_log.bind("<Key>", self._log_key_filter)

        ttk.Label(c, text="💡 Порядок: восстановление → улучшение → дополнительная постобработка",
                  style="Hint.TLabel").pack(anchor=tk.W)

    def _apply_ad_preset(self, preset):
        mapping = {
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
        generation = self._invalidate_playback()
        my_id = self._play_id
        self._ui(self.rteq_status.config, text="")
        self._ui(self.mix_lbl.config, text="")
        self._ui(self.play_lbl.config, text=label)
        threading.Thread(
            target=self._play_thread,
            args=(path, pos, my_id, generation),
            daemon=True,
        ).start()

    def _play_thread(self, path, pos, my_id, generation):
        with self._playback_lock:
            if (my_id != self._play_id or generation != self._playback_generation
                    or self._closing):
                return
            self._playing = True
            self._play_offset = pos
            self._play_start_time = _time.time()
        try:
            if PLAYER == "pygame":
                if not self._start_pygame_playback(path, generation, pos):
                    return
                duration = self._get_dur(path)
                with self._playback_lock:
                    if (my_id != self._play_id
                            or generation != self._playback_generation
                            or self._closing):
                        return
                    self._duration = duration
                self._ui(lambda: self.t_right.config(text=self._fmt(duration))
                         if my_id == self._play_id
                         and self._playback_is_current(generation) else None)
                while (my_id == self._play_id
                       and self._playing
                       and self._playback_is_current(generation)
                       and self._pygame_playback_busy(generation)):
                    _time.sleep(0.05)
                self._stop_pygame_playback_if_current(generation)
            else:
                if os.name == 'nt':
                    os.startfile(path)
                else:
                    subprocess.Popen(["xdg-open", path])
        except Exception as e:
            if my_id == self._play_id and self._playback_is_current(generation):
                self._status(f"Ошибка плеера: {e}", Theme.DANGER)
        finally:
            with self._playback_lock:
                should_clear = (
                    my_id == self._play_id
                    and generation == self._playback_generation
                    and not self._closing
                )
                if should_clear:
                    self._playing = False
            if should_clear:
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
                with self._playback_lock:
                    pygame.mixer.music.set_pos(target)
                self.t_left.config(text=self._fmt(target))
            except Exception:
                pass
            finally:
                self._seek_updating = False

    def _stop_internal(self):
        self._invalidate_playback()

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
            messagebox.showwarning(
                "Не выбраны файлы",
                "Укажите оригинал и обработанный файл: без обоих сравнивать "
                "нечего.")
            return
        if not HAS_MPL:
            messagebox.showinfo(
                "Нет модуля графиков",
                "Сравнение «до/после» строится на matplotlib, а его нет в "
                "этой установке.\n\nМожно посмотреть числовые оценки в "
                "таблице ниже; чтобы увидеть волны и спектры, установите "
                "пакет matplotlib.")
            return
        self._status("Анализирую…", Theme.ACCENT_TEXT)
        threading.Thread(target=self._analysis_bg, args=(o, p), daemon=True).start()

    def _analysis_bg(self, orig_path, proc_path):
        try:
            yo, sr = load_audio(orig_path, sr=None, mono=False, duration=60)
            yp, _ = load_audio(proc_path, sr=sr, mono=False, duration=60)
            if yo.ndim == 1:
                yo = yo[np.newaxis, :]
            if yp.ndim == 1:
                yp = yp[np.newaxis, :]
            sample_count = min(yo.shape[1], yp.shape[1])
            yo, yp = yo[:, :sample_count], yp[:, :sample_count]
            if sample_count < 2:
                raise ValueError("Фрагмент слишком короткий для анализа")
            t = np.arange(sample_count, dtype=np.float64) / sr

            def average_spectrum(channels):
                spectra = [average_power_spectrum(channel, sr) for channel in channels]
                frequencies = spectra[0][0]
                if any(not np.array_equal(frequencies, item[0]) for item in spectra[1:]):
                    raise ValueError("Не удалось согласовать частотные сетки каналов")
                return frequencies, np.mean([item[1] for item in spectra], axis=0)

            freqs, power_orig = average_spectrum(yo)
            freqs_proc, power_proc = average_spectrum(yp)
            if not np.array_equal(freqs, freqs_proc):
                raise ValueError("Не удалось согласовать частотные сетки файлов")
            eps = 1e-12
            dbo = 10 * np.log10(power_orig + eps)
            dbp = 10 * np.log10(power_proc + eps)

            def band(lo, hi):
                m = (freqs >= lo) & (freqs <= hi)
                if not m.any():
                    return (float("nan"), float("nan"))
                return (
                    10 * np.log10(np.mean(power_orig[m]) + eps),
                    10 * np.log10(np.mean(power_proc[m]) + eps),
                )

            # Use the loudest individual channel for the waveform display,
            # while spectrum and RMS aggregate energy across all channels.
            orig_channel = int(np.argmax(np.mean(yo ** 2, axis=1)))
            proc_channel = int(np.argmax(np.mean(yp ** 2, axis=1)))
            lra_orig = measure_loudness(yo.T, sr)[1]
            lra_proc = measure_loudness(yp.T, sr)[1]
            self._ui(
                self._show_comparison,
                t, yo[orig_channel], yp[proc_channel], freqs, dbo, dbp,
                band(40, 250), band(250, 5000), band(5000, 20000),
                np.sqrt(np.mean(yo ** 2)), np.sqrt(np.mean(yp ** 2)),
                lra_orig, lra_proc, orig_channel + 1, proc_channel + 1,
            )
        except Exception as e:
            self._status(f"Ошибка: {e}", Theme.DANGER)

    def _score(self, key, diff, pos_good=True, neutral=False):
        """Show a change with its direction.

        ``neutral`` is for quantities where neither direction is "better".
        Loudness used to be scored with ``pos_good=True``, so any increase was
        labelled "▲ лучше" even when the result was just louder, not better.
        """
        lbl = self.score_labels[key]
        suffix = "громче" if diff > 0 else "тише"
        if not np.isfinite(diff):
            lbl.config(text="н/д", style="TLabel")
        elif abs(diff) < 0.5:
            lbl.config(text="○ без изменений", style="TLabel")
        elif neutral:
            lbl.config(text=f"{'▲' if diff > 0 else '▼'} {suffix} "
                             f"({diff:+.1f} дБ)", style="Neutral.TLabel")
        elif (diff > 0) == pos_good:
            lbl.config(text=f"▲ лучше ({diff:+.1f} дБ)", style="Good.TLabel")
        else:
            lbl.config(text=f"▼ хуже ({diff:+.1f} дБ)", style="Bad.TLabel")

    def _show_comparison(self, t, yo, yp, freqs, dbo, dbp,
                         bb, bm, bh, ro, rp, lra_orig, lra_proc,
                         orig_channel=1, proc_channel=1):
        eps = 1e-10
        self._score("brightness", bh[1] - bh[0])
        self._score("body", bm[1] - bm[0])
        self._score("bass", bb[1] - bb[0])
        # Louder is not better: report the direction without a verdict.
        self._score("loudness", 20 * np.log10((rp + eps) / (ro + eps)),
                    neutral=True)
        lra_diff = lra_proc - lra_orig
        dynamics_text = (
            f"ΔLRA {lra_diff:+.1f} LU"
            if np.isfinite(lra_diff) else "LRA: н/д"
        )
        self.score_labels["dynamics"].config(text=dynamics_text, style="TLabel")

        self.ax_w.cla()
        self.ax_s.cla()

        step = max(1, len(t) // 5000)
        self.ax_w.plot(t[::step], yo[::step], color='#4cc9f0', alpha=.7, lw=.6,
                       label=f"Ориг CH{orig_channel}")
        self.ax_w.plot(t[::step], yp[::step], color='#f72585', alpha=.7, lw=.6,
                       label=f"Обр CH{proc_channel}")
        self.ax_w.legend(fontsize=7, facecolor=Theme.CARD, edgecolor=Theme.BORDER, labelcolor=Theme.FG)
        self.ax_w.set_title("Волна", fontsize=10, color=Theme.FG)

        max_freq = min(20000.0, float(freqs[-1]))
        mask = (freqs >= 20.0) & (freqs <= max_freq)
        self.ax_s.plot(freqs[mask], dbo[mask], color='#4cc9f0', lw=1, label="Ориг")
        self.ax_s.plot(freqs[mask], dbp[mask], color='#f72585', lw=1, label="Обр")
        self.ax_s.fill_between(freqs[mask], dbo[mask], dbp[mask],
                                where=dbp[mask] > dbo[mask], color=Theme.SUCCESS, alpha=.3)
        self.ax_s.fill_between(freqs[mask], dbo[mask], dbp[mask],
                                where=dbp[mask] < dbo[mask], color=Theme.DANGER, alpha=.3)
        self.ax_s.legend(fontsize=7, facecolor=Theme.CARD, edgecolor=Theme.BORDER, labelcolor=Theme.FG)
        self.ax_s.set_title("Спектр", fontsize=10, color=Theme.FG)
        self.ax_s.set_xscale("log")
        self.ax_s.set_xlim(20, max(20.1, max_freq))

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
    @staticmethod
    def _unsupported_reason(path):
        """Explain why ``path`` cannot be opened, or None when it can."""
        suffix = os.path.splitext(path)[1].lower()
        if suffix == ".m4a" and not _can_decode_m4a():
            return (
                "Формат .m4a требует ffmpeg или gstreamer: soundfile его не "
                "читает. Установите ffmpeg или пересохраните файл в WAV/FLAC."
            )
        return None

    def _confirm_overwrite(self, out, source=None):
        """False when ``out`` must not be written as-is.

        Two guards, both learned from auto mastering: a result that points
        at any of the sources (one path or a list) is refused outright —
        the original would be lost — and an existing file needs an explicit
        Yes, so nothing the user already has is overwritten silently.
        """
        sources = [source] if isinstance(source, str) else list(source or ())
        for src in sources:
            if src and os.path.abspath(out) == os.path.abspath(src):
                messagebox.showwarning(
                    "Результат должен быть отдельным файлом; "
                    "источник не перезаписывается.")
                return False
        if os.path.exists(out) and not messagebox.askyesno(
                "Перезаписать файл?",
                f"Файл уже существует:\n{out}\n\nЗаменить его?"):
            return False
        return True

    def _do_restore(self):
        inp = self.input_path.get()
        if not inp or not os.path.exists(inp):
            messagebox.showwarning(
                "Файл не выбран",
                "Выберите существующий файл в поле «Вход» или перетащите "
                "его в окно.")
            return
        reason = self._unsupported_reason(inp)
        if reason:
            messagebox.showerror("Формат не поддерживается", reason)
            return
        out = self.output_path.get()
        if not out:
            out = os.path.splitext(inp)[0] + "_restored.wav"
            self.output_path.set(out)
        if not self._confirm_overwrite(out, inp):
            return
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
            "output_gain_db": 0.0, "reverb_wet": 0.0,
            "limiter_threshold": -0.5,
        }
        if not self._begin_task("restore"):
            return
        threading.Thread(
            target=self._t_restore, args=(inp, out, settings), daemon=True
        ).start()

    def _t_restore(self, inp, out, settings):
        try:
            self._ui(self.restore_btn.config, state=tk.DISABLED)
            self._ui(self._start_progress, self.restore_pb)
            self._status("Восстановление…", Theme.ACCENT_TEXT)
            restorer = AudioRestorer(inp, out)
            restorer.process(
                settings, output_subtype="PCM_24",
                progress=lambda percent, msg=None: self._update_progress(
                    self.restore_pb, percent, msg))
            report = restorer.noise_report or {}
            if settings.get("noise_reduction") and not report.get("applied"):
                reason = report.get("reason") or "нет подходящего участка тишины"
                self._status("Готово, но шумоподавление не применено", Theme.WARN)
                self._ui(
                    messagebox.showwarning,
                    "Шумоподавление не применено",
                    "Файл сохранён, но шумоподавление пропущено:\n"
                    f"{reason}.\n\n"
                    "В записи нет участков тишины, по которым можно построить профиль шума. "
                    "Обработка «наугад» ухудшила бы звук, поэтому сигнал оставлен без изменений.",
                )
            else:
                self._status("Готово ✓", Theme.SUCCESS)
                extra = ""
                if report.get("applied"):
                    extra = (
                        f"Профиль шума: {report.get('coverage', 0) * 100:.0f}% "
                        f"длительности, сила {report.get('prop_decrease', 0):.2f}."
                    )
                self._ui(self._notify_saved, out, extra)
        except Exception as e:
            LOGGER.exception("Restore failed")
            self._status(f"Ошибка: {e}", Theme.DANGER)
            self._ui(messagebox.showerror, "Ошибка", str(e))
        finally:
            self._end_task("restore")
            self._ui(self._finish_progress, self.restore_pb)
            self._ui(self.restore_btn.config, state=tk.NORMAL)

    def _do_enhance(self):
        inp = self.input_path.get()
        if not inp or not os.path.exists(inp):
            messagebox.showwarning(
                "Файл не выбран",
                "Файл берётся из вкладки «Восстановление»: выберите его там "
                "или перетащите в окно.")
            return
        out = self.output_path.get()
        if not out:
            out = os.path.splitext(inp)[0] + "_enhanced.wav"
            self.output_path.set(out)
        if not self._confirm_overwrite(out, inp):
            return
        settings = {
            "noise_reduction": False, "gate_enabled": False,
            "gate_threshold": -80, "gate_ratio": 2,
            "gate_attack": 5.0, "gate_release": 200.0, "deesser": False,
            **self._get_eq_settings(),
        }
        if not self._begin_task("enhance"):
            return
        threading.Thread(
            target=self._t_enhance, args=(inp, out, settings), daemon=True
        ).start()

    def _t_enhance(self, inp, out, settings):
        try:
            self._ui(self.enhance_btn.config, state=tk.DISABLED)
            self._ui(self._start_progress, self.enhance_pb)
            self._status("Улучшение…", Theme.ACCENT_TEXT)
            AudioRestorer(inp, out).process(
                settings,
                progress=lambda percent, msg=None: self._update_progress(
                    self.enhance_pb, percent, msg))
            self._status("Готово ✓", Theme.SUCCESS)
            self._ui(self._notify_saved, out)
        except Exception as e:
            LOGGER.exception("Enhance failed")
            self._status(f"Ошибка: {e}", Theme.DANGER)
            self._ui(messagebox.showerror, "Ошибка", str(e))
        finally:
            self._end_task("enhance")
            self._ui(self._finish_progress, self.enhance_pb)
            self._ui(self.enhance_btn.config, state=tk.NORMAL)

    def _do_ai(self):
        ai_in = self.ai_input_path.get()
        if not ai_in or not os.path.exists(ai_in):
            messagebox.showwarning(
                "Файл не выбран",
                "Выберите существующий файл в поле «Файл» — это тот трек, "
                "который нужно разделить на стемы.")
            return
        ai_out = self.ai_output_folder.get()
        model = self.ai_model_var.get()
        if not self._begin_task("ai"):
            return
        token = CancelToken()
        self._cancel_tokens["ai"] = token
        # The token exists only now: without this nudge the Stop button stayed
        # "can't be interrupted" from _begin_task, which ran before the token.
        self._set_busy(True)
        self._refresh_menu_state()
        self._ui(self.ai_stop_btn.config, state=tk.NORMAL)
        threading.Thread(
            target=self._t_ai, args=(ai_in, ai_out, model, token), daemon=True
        ).start()

    def _cancel_ai(self):
        """Ask the separation thread to stop at its next checkpoint."""
        token = self._cancel_tokens.get("ai")
        if token is None or token.cancelled:
            return
        token.cancel()
        self._ui(self.ai_stop_btn.config, state=tk.DISABLED)
        self._ui(self._log, "⏹ Запрошена отмена — ждём текущего шага…")
        self._status("Отмена разделения…", Theme.WARN)
        # Token is cancelled now, so Stop must not stay lit.
        self._set_busy(True)
        self._refresh_menu_state()

    def _t_ai(self, ai_in, ai_out, model, token=None):
        token = token or CancelToken()
        try:
            self._ui(self.ai_btn.config, state=tk.DISABLED)
            self._ui(self._show_pb, self.ai_pb)
            self._ui(self._clear_log)
            self._ui(self._log, f"═══ Demucs: {model} ═══")
            self._ui(self._log, f"Файл: {ai_in}")
            self._status("AI разделение…", Theme.ACCENT_TEXT)

            result = AIStemSeparator(ai_in, ai_out).separate(
                model_name=model,
                log_cb=lambda msg: self._ui(self._log, msg),
                cancel=token)

            self._status("Разделение завершено ✓", Theme.SUCCESS)
            self._ui(self._notify_saved, result, label="Файлы в папке")
        except Cancelled:
            # A deliberate stop is not an error: report it as an outcome.
            self._ui(self._log, "\n⏹ Разделение отменено пользователем.")
            self._status("Разделение отменено", Theme.WARN)
        except Exception as e:
            err = str(e)
            LOGGER.exception("AI separation failed")
            self._ui(self._log, f"\nОШИБКА:\n{err}")
            self._status("Ошибка AI — см. лог", Theme.DANGER)
        finally:
            self._cancel_tokens.pop("ai", None)
            self._end_task("ai")
            self._ui(self.ai_stop_btn.config, state=tk.DISABLED)
            self._ui(self._hide_pb, self.ai_pb)
            self._ui(self.ai_btn.config, state=tk.NORMAL)

    # ── Mixer ──
    def _auto_load_stems(self):
        ai_in = self.ai_input_path.get()
        if not ai_in:
            messagebox.showwarning(
                "Нет стемов",
                "Сначала разделите трек на стемы на вкладке «AI Стемы», "
                "затем вернитесь к сведению.")
            return
        name = os.path.splitext(os.path.basename(ai_in))[0]
        base = os.path.join(self.ai_output_folder.get(), self.ai_model_var.get(), name)
        found = 0
        for stem in ['vocals', 'drums', 'bass', 'other', 'guitar', 'piano']:
            path = os.path.join(base, f"{stem}.wav")
            if os.path.exists(path):
                self.stem_paths[stem].set(path)
                found += 1
        if found:
            if not self.mix_output_path.get():
                self.mix_output_path.set(os.path.join(os.path.dirname(ai_in), f"{name}_remixed.wav"))
            self._status(f"Загружено {found} стемов", Theme.SUCCESS)
        else:
            messagebox.showwarning(
                "Стемы не найдены",
                f"В папке нет файлов стемов:\n{base}\n\nПроверьте, что "
                "разделение завершилось успешно.")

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

    def _collect_mix_settings(self):
        paths = {key: var.get() for key, var in self.stem_paths.items()}
        volumes = {key: var.get() for key, var in self.stem_volumes.items()}
        return paths, volumes

    def _mix_stems(self, stem_paths, stem_volumes):
        return mix_stems(stem_paths, stem_volumes)

    def _preview_mix(self):
        if PLAYER != "pygame":
            messagebox.showwarning(
                "Нет движка звука",
                "Прослушивание работает через pygame-ce, а его нет в этой "
                "установке. Микс при этом можно сохранить в файл.")
            return
        stem_paths, stem_volumes = self._collect_mix_settings()
        generation = self._invalidate_playback()
        request_id = self._mix_request_id
        self._ui(self.play_lbl.config, text="")
        self._ui(self.rteq_status.config, text="")
        threading.Thread(
            target=self._preview_mix_thread,
            args=(stem_paths, stem_volumes, request_id, generation),
            daemon=True,
        ).start()

    def _preview_mix_thread(self, stem_paths, stem_volumes, request_id, generation):
        tmp = None

        def is_current():
            return (request_id == self._mix_request_id
                    and self._playback_is_current(generation))

        def set_status(text):
            self._ui(lambda: self.mix_lbl.config(text=text) if is_current() else None)

        try:
            if not is_current():
                return
            set_status("⏳ Сведение…")
            audio, sr, headroom_db = self._mix_stems(stem_paths, stem_volumes)
            if not is_current():
                return
            fd, tmp = tempfile.mkstemp(suffix=".wav", prefix="mix_")
            os.close(fd)
            write_audio(tmp, audio, sr, subtype="PCM_16")
            if not is_current():
                return
            if not self._start_pygame_playback(tmp, generation):
                return
            if headroom_db < -0.1:
                set_status(
                    f"▶ Играет (микс тише на {-headroom_db:.1f} дБ: "
                    "сумма стемов превышала 0 дБ)"
                )
            else:
                set_status("▶ Играет")
            while is_current() and self._pygame_playback_busy(generation):
                _time.sleep(0.05)
            self._stop_pygame_playback_if_current(generation)
        except Exception as e:
            if is_current():
                self._ui(messagebox.showerror, "Ошибка", str(e))
        finally:
            if tmp and os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    LOGGER.warning("Could not remove temporary mix preview %s", tmp)
            if is_current():
                set_status("")

    def _stop_mix(self):
        self._invalidate_playback()
        self.mix_lbl.config(text="")

    def _save_mix(self):
        out = self.mix_output_path.get()
        if not out:
            messagebox.showwarning(
                "Не указан результат",
                "Укажите, куда сохранить сведённый файл — поле «Результат» "
                "на этой вкладке.")
            return
        stem_paths, stem_volumes = self._collect_mix_settings()
        if not self._confirm_overwrite(out, stem_paths):
            return
        if not self._begin_task("mix"):
            return
        threading.Thread(
            target=self._save_mix_thread,
            args=(stem_paths, stem_volumes, out),
            daemon=True,
        ).start()

    def _save_mix_thread(self, stem_paths, stem_volumes, out):
        try:
            self._ui(self._show_pb, self.mix_pb)
            self._status("Сведение…", Theme.ACCENT_TEXT)
            audio, sr, headroom_db = self._mix_stems(stem_paths, stem_volumes)
            write_audio(out, audio, sr, subtype="PCM_24", dither=True)
            self._status("Микс сохранён ✓", Theme.SUCCESS)
            extra = "Формат: WAV PCM 24-bit"
            if headroom_db < -0.1:
                extra += (
                    f"\n\nСумма стемов превышала 0 дБ, поэтому весь микс "
                    f"уменьшен на {-headroom_db:.1f} дБ с сохранением баланса. "
                    "Если тихая партия стала слишком тихой, поднимите её ползунок "
                    "и сохраните снова."
                )
            self._ui(self._notify_saved, out, extra)
        except Exception as e:
            self._status(f"Ошибка: {e}", Theme.DANGER)
            self._ui(messagebox.showerror, "Ошибка", str(e))
        finally:
            self._end_task("mix")
            self._ui(self._hide_pb, self.mix_pb)

    # ── Track Analysis ──
    def _do_analyze(self):
        path = self.analyze_path.get()
        if not path or not os.path.exists(path):
            messagebox.showwarning(
                "Файл не выбран",
                "Выберите файл для анализа в поле «Файл» на этой вкладке.")
            return
        if not self._begin_task("analyze"):
            return
        threading.Thread(target=self._t_analyze, args=(path,), daemon=True).start()

    def _t_analyze(self, path):
        try:
            self._ui(self.analyze_btn.config, state=tk.DISABLED)
            self._ui(self._show_pb, self.analyze_pb)
            self._status("Анализирую трек…", Theme.ACCENT_TEXT)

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

        def metric(value, unit):
            return f"{value:.1f} {unit}" if np.isfinite(value) else "н/д"

        channels = r['channels']
        ref_db = r.get('reference_band_db', float("nan"))
        channel_label = {1: "моно", 2: "стерео"}.get(
            channels, f"{channels}-канальный"
        )
        if channels >= 3:
            stereo_section = [
                "🔊 КАНАЛЫ",
                "  Стерео-метрики: н/д (раскладка многоканального файла неизвестна)",
            ]
        else:
            width = r['stereo_width']
            width_label = (
                'моно' if width < 0.05 else 'узко' if width < 0.2 else
                'норм' if width < 0.5 else 'широко'
            )
            stereo_section = [
                "🔊 СТЕРЕО",
                f"  Моно: {'Да' if r['is_mono'] else 'Нет'}",
                f"  Ширина: {width:.3f} ({width_label})",
                f"  Корреляция L/R: {r['stereo_corr']:.3f}",
            ]
        peak_note = (
            "выше 0 dBFS" if r['over_full_scale_samples'] else
            "почти full scale" if r['peak_db'] >= -0.1 else
            "малый запас" if r['peak_db'] > -1.0 else "OK"
        )

        lines = [
            f"{'═' * 60}",
            f"  🔍 АНАЛИЗ: {r['filename']}",
            f"{'═' * 60}", "",
            "📋 ФАЙЛ",
            f"  Формат:      {r['format']} / {r['subtype']}",
            f"  Каналы:      {r['channels']} ({channel_label})",
            f"  Частота:     {r['sr']} Гц",
            f"  Длительность:{ft(r['duration'])} ({r['duration']:.2f} сек)",
            f"  Размер:      {r['file_size_mb']:.1f} МБ",
            f"  Битрейт:     {r['bitrate_kbps']:.0f} кбит/с", "",
            f"{'─' * 60}",
            "🔊 ГРОМКОСТЬ",
            f"  Sample peak: {r['peak_db']:.1f} dBFS ({peak_note})",
            f"  RMS level:   {r['rms_db']:.1f} dBFS",
            f"  Integrated:  {metric(r['lufs_integrated'], 'LUFS')}",
            f"  Crest factor: {r['crest_factor_db']:.1f} dB",
            f"  EBU LRA:     {metric(r['loudness_range_lu'], 'LU')}",
            f"{'─' * 60}",
            "📊 СПЕКТРАЛЬНЫЙ БАЛАНС", "",
            f"  {'Полоса':<16} {'Диапазон':<14} {'%':>6} {'дБ':>8} {'Δ дБ':>7}",
            f"  {'─' * 16} {'─' * 14} {'─' * 6} {'─' * 8} {'─' * 7}",
        ]

        for key, name in [
            ('band_sub_bass', 'Саб-бас'), ('band_bass', 'Бас'),
            ('band_low_mid', 'Низ. серед.'), ('band_mid', 'Середина'),
            ('band_high_mid', 'Верх. серед.'), ('band_high', 'Верхние'),
            ('band_air', 'Воздух'),
        ]:
            b = r[key]
            if np.isfinite(b['pct']):
                bar_len = min(25, max(0, int(b['pct'] / 2)))
                bar = '█' * bar_len + '░' * (25 - bar_len)
                pct_text = f"{b['pct']:>5.1f}%"
            else:
                bar = "частота недоступна"
                pct_text = f"{'н/д':>6}"
            db_text = f"{b['db']:>7.1f}" if np.isfinite(b['db']) else f"{'н/д':>7}"
            rel = b['db'] - ref_db if np.isfinite(b['db']) and np.isfinite(ref_db) else float("nan")
            rel_text = f"{rel:>+7.1f}" if np.isfinite(rel) else f"{'н/д':>7}"
            lines.append(f"  {name:<16} {b['range']:<14} {pct_text} {db_text} {rel_text}")
            lines.append(f"  {'':16} {bar}")

        def percent(value):
            return f"{value:.0f}%" if np.isfinite(value) else "н/д"

        lines.extend([
            "",
            "  Δ дБ — уровень относительно полосы 500 Гц – 2 кГц; именно эти отклонения",
            "  используются в рекомендациях и диагнозах.",
            f"  Справочно, доли энергии: НЧ {percent(r['pct_low'])} | СЧ {percent(r['pct_mid'])} | "
            f"ВЧ {percent(r['pct_high'])} (у плотной музыки почти не различаются).",
            f"  Центроид: {r['spectral_centroid_hz']:.0f} Гц  "
            f"({'тёмный' if r['spectral_centroid_hz'] < 1500 else 'нормальный' if r['spectral_centroid_hz'] < 3000 else 'яркий'})",
            "", f"{'─' * 60}",
            *stereo_section,
            "", f"{'─' * 60}",
            f"🎵 ХАРАКТЕР: {TrackAnalyzer.GENRE_PROFILES.get(r['character'], {}).get('label', r['character'])}",
            "", f"{'═' * 60}",
            f"⚠ ПРОБЛЕМЫ ({len(r['issues'])})", f"{'═' * 60}",
        ])
        for _, title, desc in r['issues']:
            lines.extend([f"  {title}", f"    → {desc}", ""])

        lines.extend([f"{'═' * 60}", "💡 РЕКОМЕНДАЦИИ", f"{'═' * 60}"])
        for rec in r['recommendations']:
            lines.append(f"  {rec}")

        s = r.get('suggested_settings', {})
        if s:
            lines.extend([
                "", f"{'═' * 60}",
                "🎛 НАСТРОЙКИ (кнопка «Применить»)", f"{'═' * 60}",
                f"  EQ НЧ:    {s.get('eq_bass', 0):+.1f} дБ",
                f"  EQ СЧ:    {s.get('eq_mid', 0):+.1f} дБ",
                f"  EQ ВЧ:    {s.get('eq_high', 0):+.1f} дБ",
                f"  Комп:     {s.get('comp_threshold', 0):.0f} дБ, ratio {s.get('comp_ratio', 2):.1f}",
                f"  Лимитер:  {s.get('limiter', -0.5):.1f} дБ",
                f"  Gain:     {s.get('output_gain_db', 0):+.1f} дБ",
                f"  Реверб:   {s.get('reverb_wet', 0):.2f}",
            ])
        lines.extend(["", f"{'═' * 60}"])
        t.insert("1.0", "\n".join(lines))

    def _apply_suggestions(self):
        if not self._suggested:
            messagebox.showinfo(
                "Анализа ещё нет",
                "Сначала нажмите «Анализировать», затем применяйте "
                "рекомендации.")
            return
        s = self._suggested
        self.eq_bass_gain.set(round(s.get('eq_bass', 0), 1))
        self.eq_mid_gain.set(round(s.get('eq_mid', 0), 1))
        self.eq_high_gain.set(round(s.get('eq_high', 0), 1))
        self.compressor_threshold.set(round(s.get('comp_threshold', -18)))
        self.compressor_ratio.set(round(s.get('comp_ratio', 3), 1))
        self.output_gain_db.set(round(s.get('output_gain_db', 0.0), 1))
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
            messagebox.showwarning(
                "Файл не выбран",
                "Выберите файл в поле «Вход» или нажмите «← авто», чтобы "
                "взять результат с другой вкладки.")
            return
        out = self.ad_output.get()
        if not out:
            out = os.path.splitext(inp)[0] + "_postprocessed.wav"
            self.ad_output.set(out)
        if not self._confirm_overwrite(out, inp):
            return
        settings = collect_postprocess_settings(lambda name: getattr(self, name).get())
        if not self._begin_task("antidetect"):
            return
        threading.Thread(
            target=self._t_antidetect, args=(inp, out, settings), daemon=True
        ).start()

    def _t_antidetect(self, inp, out, settings):
        try:
            self._ui(self.ad_btn.config, state=tk.DISABLED)
            self._ui(self._show_pb, self.ad_pb)
            self._ui(self.ad_status.config, text="⏳ Обработка…")
            self._ui(self.ad_log.delete, "1.0", tk.END)

            processor = AntiDetectProcessor(inp)

            def safe_log(msg):
                self._ui(lambda: (self.ad_log.insert(tk.END, msg + "\n"),
                                  self.ad_log.see(tk.END)))

            audio, sr = processor.process(settings, log_cb=safe_log)

            write_audio(out, audio, sr, subtype='PCM_24', format='WAV')

            self._ui(lambda: (self.ad_log.insert(tk.END, f"\n💾 Сохранено: {out}\n"),
                              self.ad_log.see(tk.END)))
            self._status("Постобработка завершена ✓", Theme.SUCCESS)
            self._ui(self.ad_status.config, text="✓ Готово")
            self._ui(self._notify_saved, out)

        except Exception as e:
            LOGGER.exception("Audio post-processing failed")
            self._status(f"Ошибка: {e}", Theme.DANGER)
            self._ui(self.ad_status.config, text="")
            self._ui(messagebox.showerror, "Ошибка", str(e))
        finally:
            self._end_task("antidetect")
            self._ui(self._hide_pb, self.ad_pb)
            self._ui(self.ad_btn.config, state=tk.NORMAL)

    def _tab_system(self):
        c = ttk.Frame(self.system_frame, padding=(18, 14, 18, 12))
        c.pack(fill=tk.BOTH, expand=True)
        ttk.Label(c, text="Системная диагностика",
                  style="Header.TLabel").pack(anchor=tk.W)
        ttk.Label(c, text="Показывает версии зависимостей и состояние окружения",
                  style="Sub.TLabel").pack(anchor=tk.W, pady=(0, 10))
        toolbar = ttk.Frame(c)
        toolbar.pack(fill=tk.X, pady=(0, 8))
        self.system_refresh_btn = ttk.Button(
            toolbar, text="Обновить", command=self._refresh_system_check, width=16
        )
        self.system_refresh_btn.pack(side=tk.LEFT)
        self.system_text, system_bar = _dark_log(
            c, height=28, wrap=tk.WORD, font=("Consolas", 10),
            bg=Theme.BG2, fg=Theme.FG, insertbackground=Theme.FG,
            selectbackground=Theme.ACCENT, relief='flat', borderwidth=0)
        system_bar.pack(side=tk.RIGHT, fill=tk.Y)
        self.system_text.pack(fill=tk.BOTH, expand=True)
        self.system_text.bind("<Key>", self._log_key_filter)
        self._refresh_system_check()

    def _refresh_system_check(self):
        if self._system_check_running:
            return
        self._system_check_running = True
        self.system_refresh_btn.config(state=tk.DISABLED)
        self.system_text.delete("1.0", tk.END)
        self.system_text.insert("1.0", "Проверка окружения…\n")
        threading.Thread(target=self._system_check_bg, daemon=True).start()

    def _system_check_bg(self):
        try:
            report = run_system_check()
            lines = [
                f"Python:   {report['python']}",
                f"Platform: {report['platform']}",
                "",
                "Modules:",
            ]
            for name, status in report["modules"].items():
                lines.append(f"  {name:<12} {status}")
        except Exception as exc:
            LOGGER.exception("System check failed")
            lines = [f"Проверка завершилась ошибкой: {exc}"]
        self._ui(self._show_system_report, lines)

    def _show_system_report(self, lines):
        self._system_check_running = False
        self.system_text.delete("1.0", tk.END)
        self.system_text.insert("1.0", "\n".join(lines))
        self.system_refresh_btn.config(state=tk.NORMAL)

    # ── Карта уверенности ─────────────────────
    def _show_confidence_map(self):
        """Show where the evidence says "noise" and where nothing may be touched.

        The point is not another plot: it is a decision the user can check.
        Every cell is the meeting point of independent tests (pauses, tonal
        behaviour, continuity), and cells where they disagree are shown as
        unknown instead of being quietly processed.
        """
        path = self.analyze_path.get() or self.input_path.get()
        if not path or not os.path.exists(path):
            messagebox.showwarning("Карта уверенности",
                                   "Сначала выберите файл для анализа")
            return
        if not self._begin_task("confidence"):
            return
        win = tk.Toplevel(self.root)
        win.title("Карта уверенности — что доказано шумом")
        win.geometry("980x640")
        win.configure(bg=Theme.BG)
        header = ttk.Label(win, text="Анализ…", style="Hint.TLabel",
                           wraplength=940, justify=tk.LEFT)
        header.pack(fill=tk.X, padx=12, pady=(10, 4))
        plot_frame = ttk.Frame(win)
        plot_frame.pack(fill=tk.BOTH, expand=True, padx=12, pady=6)
        legend = ttk.Label(win, text="", style="Hint.TLabel",
                           wraplength=940, justify=tk.LEFT)
        legend.pack(fill=tk.X, padx=12, pady=(0, 10))

        def worker():
            try:
                audio, sr = load_audio(path, sr=None, mono=False, duration=90)
                if audio.ndim == 1:
                    audio = audio[np.newaxis, :]
                result = analyse_confidence(audio, sr)
                self._ui(self._render_confidence, win, plot_frame, header,
                         legend, result, path)
            except Exception as exc:
                LOGGER.exception("Confidence map failed")
                self._ui(messagebox.showerror, "Карта уверенности", str(exc))
                self._ui(win.destroy)
            finally:
                self._end_task("confidence")

        threading.Thread(target=worker, daemon=True).start()

    def _render_confidence(self, win, plot_frame, header, legend, result, path):
        if not win.winfo_exists():
            return
        f = result.fractions()
        parts = [
            f"Файл: {os.path.basename(path)}",
            result.verdict,
            (f"Доказанный шум {f['noise'] * 100:.0f}% · сигнал "
             f"{f['signal'] * 100:.0f}% · неясно {f['uncertain'] * 100:.0f}%"
             + (f" · тишина {f['silent'] * 100:.0f}%" if f['silent'] > 0.01 else "")),
        ]
        if result.stats.get("truncated"):
            parts.append(f"Показаны первые {result.stats['duration']:.0f} с.")
        header.config(text="\n".join(parts))
        legend.config(text=(
            "Зелёный — все проверки согласны, что это шум. "
            "Синий — все согласны, что это материал, и его нельзя трогать. "
            "Серый — проверки расходятся: честный ответ «неизвестно», "
            "и именно эти участки обычные денойзеры портят молча."))

        if not HAS_MPL or Figure is None:
            ttk.Label(plot_frame,
                      text="Для карты нужен matplotlib").pack(pady=20)
            return
        fig = Figure(figsize=(9.4, 4.4), dpi=95, facecolor=Theme.BG)
        ax = fig.add_subplot(111)
        # Four-colour map: grey (unknown) makes disagreement visible at a glance.
        from matplotlib.colors import ListedColormap
        # Index order is the CELL_* value: silent, noise, signal, uncertain.
        colours = {CELL_NOISE: "#25a35a", CELL_SIGNAL: "#3d7dd8",
                   CELL_UNCERTAIN: "#8a8a8a", 0: "#2b2b2b"}
        cmap = ListedColormap([colours[index] for index in range(4)])
        ax.imshow(result.classes, aspect="auto", origin="lower", cmap=cmap,
                  vmin=0, vmax=CELL_UNCERTAIN,
                  extent=[result.times[0], result.times[-1],
                          result.frequencies[0], result.frequencies[-1]])
        ax.set_yscale("symlog", linthresh=500)
        ax.set_ylim(0, 16000)
        ax.set_xlabel("Время, с")
        ax.set_ylabel("Частота, Гц")
        ax.set_title("Что доказано: шум / материал / неизвестно", color="#ddd")
        ax.tick_params(colors="#bbb")
        for spine in ax.spines.values():
            spine.set_color("#555")
        ax.set_facecolor("#141414")
        canvas = FigureCanvasTkAgg(fig, master=plot_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _show_noise_check(self):
        """Report both noise estimates side by side.

        The point is not the number but whether two independent looks agree.
        """
        path = self.analyze_path.get() or self.input_path.get()
        if not path or not os.path.exists(path):
            messagebox.showwarning("Шум", "Сначала выберите файл для анализа")
            return
        if not self._begin_task("noise_check"):
            return

        def worker():
            try:
                audio, sr = load_audio(path, sr=None, mono=False, duration=60)
                estimate = estimate_noise_two_ways(audio, sr)
                lines = [estimate.describe()]
                if estimate.reason:
                    lines.append(estimate.reason)
                lines.append(
                    f"Паузы использованы: {estimate.statistics['pause_frames']} "
                    f"из {estimate.statistics['frames']} кадров; "
                    f"динамика {estimate.statistics['dynamic_range_db']:.1f} дБ.")
                lines.append(
                    "Совпадение двух независимых оценок — довод в пользу того, "
                    "что шум измерен, а не выдуман. Расхождение означает, что "
                    "один из взглядов обманывается материалом."
                    if estimate.usable else
                    "Действовать по такому измерению нельзя: оценки не сошлись.")
                self._ui(messagebox.showinfo, "Шум — два измерения",
                         "\n\n".join(lines))
            except Exception as exc:
                LOGGER.exception("Noise check failed")
                self._ui(messagebox.showerror, "Шум", str(exc))
            finally:
                self._end_task("noise_check")

        threading.Thread(target=worker, daemon=True).start()

    # ── Комната ───────────────────────────────
    def _show_room_tool(self):
        """Measure the room and offer to shorten its tail.

        The measurement runs first and is always shown, even when nothing will
        be changed: "your room is 0.5 s" is useful on its own, and "we could not
        prove a room" is better than silently reverting nothing.
        """
        path = self.analyze_path.get() or self.input_path.get()
        if not path or not os.path.exists(path):
            messagebox.showwarning("Комната", "Сначала выберите файл для анализа")
            return
        if not self._begin_task("room"):
            return
        win = tk.Toplevel(self.root)
        win.title("Комната — измерение и удаление эха")
        win.geometry("620x400")
        win.configure(bg=Theme.BG)
        text = ttk.Label(win, text="Измеряю послезвучие…", style="Hint.TLabel",
                         wraplength=580, justify=tk.LEFT)
        text.pack(fill=tk.X, padx=14, pady=(14, 6))
        result_frame = ttk.Frame(win)
        result_frame.pack(fill=tk.BOTH, expand=True, padx=14, pady=6)
        state = {"audio": None, "sr": None, "profile": None}

        def worker():
            try:
                audio, sr = load_audio(path, sr=None, mono=False, duration=30)
                if audio.ndim == 1:
                    audio = audio[np.newaxis, :]
                profile = measure_room(audio, sr)
                state.update(audio=audio, sr=sr, profile=profile)
                self._ui(self._render_room, text, result_frame, profile, apply_btn)
            except Exception as exc:
                LOGGER.exception("Room measurement failed")
                self._ui(messagebox.showerror, "Комната", str(exc))
                self._ui(win.destroy)
            finally:
                self._end_task("room")

        def apply():
            if state["profile"] is None or not state["profile"].usable:
                messagebox.showinfo("Комната", "Измерение не подтверждено — менять звук нельзя")
                return
            out = os.path.splitext(path)[0] + "_dereverb.wav"
            out = filedialog.asksaveasfilename(
                title="Сохранить без эха", defaultextension=".wav",
                initialfile=os.path.basename(out),
                filetypes=[("WAV", "*.wav")])
            if not out:
                return
            if not self._begin_task("room_apply"):
                return

            def run():
                try:
                    full, sr = load_audio(path, sr=None, mono=False)
                    if full.ndim == 1:
                        full = full[np.newaxis, :]
                    cleaned = reduce_reverb(full, sr, state["profile"], 0.6)
                    write_audio(out, cleaned, sr, subtype="PCM_24",
                                channels_first=True, dither=True)
                    self._status(f"Сохранено без эха: {os.path.basename(out)}",
                                 Theme.SUCCESS)
                    self._ui(self._notify_saved, out)
                except Exception as exc:
                    LOGGER.exception("Dereverb failed")
                    self._ui(messagebox.showerror, "Ошибка", str(exc))
                finally:
                    self._end_task("room_apply")

            threading.Thread(target=run, daemon=True).start()

        buttons = ttk.Frame(win)
        buttons.pack(fill=tk.X, padx=14, pady=(0, 12))
        apply_btn = ttk.Button(buttons, text="Применить и сохранить", command=apply,
                               state=tk.DISABLED)
        apply_btn.pack(side=tk.LEFT)
        ttk.Button(buttons, text="Закрыть", command=win.destroy).pack(side=tk.RIGHT)

        threading.Thread(target=worker, daemon=True).start()

    def _render_room(self, text, result_frame, profile, apply_btn):
        if not text.winfo_exists():
            return
        lines = [profile.describe()]
        if profile.usable:
            bands = " · ".join(
                f"{int(profile.band_edges_hz[index])}-{int(profile.band_edges_hz[index + 1])} Гц: "
                f"{value * 1000:.0f} мс"
                for index, value in enumerate(profile.rt60_by_band)
                if np.isfinite(value))
            lines.append(f"По полосам: {bands}")
            lines.append(
                "Измерение подтверждено: полосы согласны, есть настоящие атаки. "
                "Можно сократить хвост — прямой звук при этом не трогается.")
        else:
            lines.append(
                "Звук изменяться не будет: без подтверждённого измерения любая "
                "правка была бы догадкой.")
        text.config(text="\n\n".join(lines))
        if apply_btn is not None and profile.usable:
            apply_btn.config(state=tk.NORMAL)

    def _del_placeholder(self):
        pass

    def __del__(self):
        if hasattr(self, '_rteq'):
            self._rteq.cleanup()


if __name__ == "__main__":
    root = tk.Tk()
    app = AudioEnhancerGUI(root)
    root.mainloop()
