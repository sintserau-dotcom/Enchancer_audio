"""Regression tests for the UI defects fixed alongside the preview bug.

* the "loudness" score was shown as "▲ лучше" for any increase, because
  ``_score`` defaulted to ``pos_good=True`` and louder is not better;
* every open dialog had its own hard-coded filter list, and they disagreed:
  the restoration tab hid .ogg, while other tabs offered .m4a even though
  soundfile cannot read MP4 and audioread needs ffmpeg/gstreamer;
* the enhancement tab read the paths from the restoration tab without showing
  them, so it could silently process a different file.
"""

import sys
import types
import unittest


# ui.gui imports tkinter at module level; provide a minimal stub when Tk is not
# installed (Linux CI, headless containers).
try:  # pragma: no cover - depends on the interpreter build
    import tkinter  # noqa: F401
except Exception:  # pragma: no cover
    stub = types.ModuleType("tkinter")

    class _TclError(Exception):
        pass

    class _Widget:
        def __init__(self, *a, **kw):
            pass

        def __getattr__(self, name):
            return lambda *a, **kw: None

    class _Var:
        def __init__(self, value=None, master=None, **kw):
            self._v = value
            self._traces = []

        def get(self):
            return self._v

        def set(self, value):
            self._v = value
            for callback in self._traces:
                callback()

        # Real tkinter variables expose trace_add since Python 3.6; the GUI
        # enables and disables the noise-gate sliders through it, so the stub
        # has to provide it or the import-time call fails.
        def trace_add(self, mode, callback):
            self._traces.append(lambda *a, **kw: callback(*a, **kw))
            return "trace"

    stub.Tk = _Widget
    stub.TclError = _TclError
    stub.Menu = _Widget
    for name in ("StringVar", "DoubleVar", "BooleanVar", "IntVar"):
        setattr(stub, name, _Var)
    for const, value in dict(
        END="end", EW="ew", NS="ns", NSEW="nsew", W="w", E="e", N="n", S="s",
        LEFT="left", RIGHT="right", BOTH="both", X="x", Y="y",
        NORMAL="normal", DISABLED="disabled", HORIZONTAL="horizontal",
        WORD="word", CENTER="center", ANCHOR="anchor",
    ).items():
        setattr(stub, const, value)

    ttk = types.ModuleType("tkinter.ttk")
    for name in ("Frame", "Label", "Button", "Entry", "Notebook", "LabelFrame",
                 "Scale", "Spinbox", "Progressbar", "Checkbutton",
                 "Radiobutton", "Style", "Combobox"):
        setattr(ttk, name, _Widget)
    stub.ttk = ttk

    filedialog = types.ModuleType("tkinter.filedialog")
    filedialog.askopenfilename = lambda **kw: ""
    filedialog.asksaveasfilename = lambda **kw: ""
    filedialog.askdirectory = lambda **kw: ""
    stub.filedialog = filedialog

    messagebox = types.ModuleType("tkinter.messagebox")
    messagebox.showinfo = messagebox.showwarning = messagebox.showerror = (
        lambda *a, **kw: None)
    messagebox.askyesno = lambda *a, **kw: True
    stub.messagebox = messagebox

    scrolled = types.ModuleType("tkinter.scrolledtext")
    scrolled.ScrolledText = _Widget
    stub.scrolledtext = scrolled

    sys.modules["tkinter"] = stub
    sys.modules["tkinter.ttk"] = ttk
    sys.modules["tkinter.filedialog"] = filedialog
    sys.modules["tkinter.messagebox"] = messagebox
    sys.modules["tkinter.scrolledtext"] = scrolled


class _Label:
    """Stand-in for a score label that records what was written to it."""

    def __init__(self):
        self.text = None
        self.style = None

    def config(self, text=None, style=None):
        self.text = text
        self.style = style


class ScoreDisplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ui import gui
        cls.gui = gui

    def setUp(self):
        # Call the real method without building the whole window.
        self.app = self.gui.AudioEnhancerGUI.__new__(self.gui.AudioEnhancerGUI)
        self.app.score_labels = {"loudness": _Label(), "brightness": _Label()}

    def test_louder_is_not_called_better(self):
        self.app._score("loudness", 3.2, neutral=True)
        label = self.app.score_labels["loudness"].text
        self.assertIn("громче", label)
        self.assertNotIn("лучше", label)
        self.assertEqual(self.app.score_labels["loudness"].style,
                         "Neutral.TLabel")

    def test_quieter_is_not_called_worse(self):
        self.app._score("loudness", -3.2, neutral=True)
        label = self.app.score_labels["loudness"].text
        self.assertIn("тише", label)
        self.assertNotIn("хуже", label)

    def test_tonal_changes_keep_their_verdict(self):
        self.app._score("brightness", 4.0)
        self.assertIn("лучше", self.app.score_labels["brightness"].text)
        self.app._score("brightness", -4.0)
        self.assertIn("хуже", self.app.score_labels["brightness"].text)

    def test_small_change_is_neutral(self):
        self.app._score("loudness", 0.2, neutral=True)
        self.assertIn("без изменений",
                      self.app.score_labels["loudness"].text)

    def test_non_finite_is_reported_as_unknown(self):
        self.app._score("loudness", float("nan"), neutral=True)
        self.assertEqual(self.app.score_labels["loudness"].text, "н/д")


class FileDialogFilterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ui import gui
        cls.gui = gui

    def test_all_dialogs_use_the_shared_filter(self):
        source = open(self.gui.__file__, encoding="utf-8").read()
        # No dialog may keep a hard-coded list: that is how the tabs drifted
        # apart (one hid .ogg, another offered an undecodable .m4a).
        self.assertNotIn('filetypes=[("Audio"', source)
        self.assertNotIn('"*.wav *.flac *.mp3 *.ogg *.m4a"', source)

    def test_filter_lists_known_formats(self):
        patterns = self.gui.audio_filetypes()[0][1]
        for extension in ("*.wav", "*.flac", "*.mp3", "*.ogg"):
            self.assertIn(extension, patterns)

    def test_m4a_only_offered_when_decodable(self):
        can_decode = self.gui._can_decode_m4a()
        patterns = self.gui.audio_filetypes()[0][1]
        self.assertEqual("*.m4a" in patterns, can_decode)

    def test_unsupported_m4a_has_a_clear_message(self):
        reason = self.gui.AudioEnhancerGUI._unsupported_reason("track.m4a")
        if self.gui._can_decode_m4a():
            self.assertIsNone(reason)
        else:
            self.assertIn("ffmpeg", reason)

    def test_supported_formats_have_no_reason(self):
        for name in ("a.wav", "a.flac", "a.mp3", "a.ogg"):
            self.assertIsNone(
                self.gui.AudioEnhancerGUI._unsupported_reason(name))


class WindowSizingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ui import gui
        cls.gui = gui

    def _fit(self, screen_w, screen_h):
        app = self.gui.AudioEnhancerGUI.__new__(self.gui.AudioEnhancerGUI)
        recorded = {}

        class Root:
            def winfo_screenwidth(self):
                return screen_w

            def winfo_screenheight(self):
                return screen_h

            def geometry(self, value):
                recorded["geometry"] = value

            def minsize(self, width, height):
                recorded["minsize"] = (width, height)

        app.root = Root()
        app._fit_window()
        return recorded

    def test_small_laptop_screen_is_fully_used(self):
        recorded = self._fit(1366, 768)
        width, height = recorded["minsize"]
        # The old fixed 920 px height did not fit a 768 px display at all.
        self.assertLessEqual(height, 768)
        self.assertGreaterEqual(height, 600)
        self.assertLessEqual(width, 1366)

    def test_large_screen_does_not_grow_unbounded(self):
        recorded = self._fit(2560, 1440)
        self.assertIn("1200x920", recorded["geometry"])


if __name__ == "__main__":
    unittest.main()
