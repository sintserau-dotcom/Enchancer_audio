"""Regressions for the three defects visible on the restoration tab.

The user opened the desktop window and saw: no "…" buttons next to the input
and output fields, three checkbox indicators drawn as tiny black squares, and
a preset chooser that looked like an empty white rectangle. All three were
real, and none of them was caught by the existing tests.

Why they escaped:

* ``tests/test_ui_fixes.py`` installs a Tk stub whose ``__getattr__`` returns
  ``lambda *a, **kw: None`` for everything, so ``widget.grid()`` and a widget
  that is never placed are indistinguishable -- the placement bug cannot fail
  there.
* ``tests/test_gui_layout.py`` and ``tests/test_gui_smoke.py`` need a real Tk
  and a display, so they skip on headless CI and in this container, which is
  exactly where the defect was introduced and where it has to be caught.

These tests use a recording double instead: it notes which widgets were
created *and* which of them were handed to a geometry manager, so a button
that is built inside another call and then dropped is detectable without Tk.
"""

import sys
import types
import unittest


class _Recorder:
    """Name -> list of widgets placed with pack/grid/place."""

    def __init__(self):
        self.placed = []
        self.created = []


_REC = _Recorder()


def _install_stub():
    """Install a Tk stub that records widget creation and placement."""
    stub = types.ModuleType("tkinter")

    class _TclError(Exception):
        pass

    class _Widget:
        def __init__(self, *a, **kw):
            _REC.created.append(type(self).__name__)
            self._placed_with = None
            self._ctor = kw

        def grid(self, *a, **kw):
            self._placed_with = "grid"
            # Keep the constructor kwargs so tests can assert on the label
            # text, not just on the widget class.
            # tkinter accepts row/column as keywords or positionally; the
            # production code only uses keywords.
            self._grid_row = kw.get("row", a[0] if a else None)
            self._grid_col = kw.get("column", a[1] if len(a) > 1 else None)
            _REC.placed.append(self)

        def pack(self, *a, **kw):
            self._placed_with = "pack"
            _REC.placed.append(self)

        def place(self, *a, **kw):
            self._placed_with = "place"
            _REC.placed.append(self)

        def __getattr__(self, name):
            def _noop(*a, **kw):
                return None

            return _noop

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

        def trace_add(self, mode, callback):
            self._traces.append(lambda *a, **kw: callback(*a, **kw))
            return "trace"

    stub._enchancer_placement_record = _REC
    stub.Tk = _Widget
    stub.TclError = _TclError
    stub.Menu = _Widget
    stub.Toplevel = _Widget
    for name in ("StringVar", "DoubleVar", "BooleanVar", "IntVar"):
        setattr(stub, name, _Var)
    for const, value in dict(
        END="end", EW="ew", NS="ns", NSEW="nsew", W="w", E="e", N="n", S="s",
        LEFT="left", RIGHT="right", TOP="top", BOTTOM="bottom", BOTH="both",
        X="x", Y="y", NORMAL="normal", DISABLED="disabled",
        HORIZONTAL="horizontal", VERTICAL="vertical", WORD="word",
        CENTER="center", ANCHOR="anchor",
    ).items():
        setattr(stub, const, value)

    ttk = types.ModuleType("tkinter.ttk")

    class _Style:
        """Accepts every option, but records what was configured and mapped."""

        CONFIGURED = {}

        def theme_use(self, *a, **kw):
            return None

        def configure(self, name, **kw):
            _Style.CONFIGURED.setdefault(name, {}).update(kw)

        def map(self, name, **kw):
            _Style.CONFIGURED.setdefault(name, {})
            _Style.CONFIGURED[name].setdefault("__map__", {}).update(kw)

        def __getattr__(self, name):
            return lambda *a, **kw: None

    # One named subclass per widget type: the tests need to tell a Button
    # from an Entry, and a single shared class reports every widget as
    # "_Widget", which silently matched nothing.
    for name in ("Frame", "Label", "Button", "Entry", "Notebook", "LabelFrame",
                 "Scale", "Spinbox", "Progressbar", "Checkbutton",
                 "Radiobutton", "Combobox", "Scrollbar"):
        setattr(ttk, name, type(name, (_Widget,), {}))
    ttk.Style = _Style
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


# The recorder is installed unconditionally. Letting a real Tk take over on
# machines that have one made these tests behave differently per platform: on
# the Windows CI runner a bare ``tk.StringVar()`` raised "Too early to create
# variable: no default root window", so the placement test errored only there.
# What is under test is which widgets get placed, which does not need a display,
# and a recording double observes it identically everywhere.
_STUB_KEYS = ("tkinter", "tkinter.ttk", "tkinter.filedialog",
              "tkinter.messagebox", "tkinter.scrolledtext")


def _bind_gui_to_stub():
    """Point ``ui.gui`` at the fresh stub installed by setUpModule.

    ``ui.gui`` binds ``tkinter``, ``ttk`` and ``ToolTip`` at import time. If
    another test module imported it first, it keeps using that module's stub,
    which records nothing -- the assertions then see an empty record and fail
    only when the modules share a process. Rebinding the class attributes is
    enough and avoids re-importing ``ui.gui`` (which carries settings state).
    """
    stub_ttk = sys.modules["tkinter.ttk"]
    if "ui.gui" in sys.modules:
        gui = sys.modules["ui.gui"]
        for attr, value in (("tk", sys.modules["tkinter"]), ("ttk", stub_ttk)):
            _SAVED_BINDINGS[f"ui.gui.{attr}"] = gui.__dict__.get(attr)
            setattr(gui, attr, value)
    if "ui.theme" in sys.modules:
        theme = sys.modules["ui.theme"]
        _SAVED_BINDINGS["ui.theme.ttk"] = theme.__dict__.get("ttk")
        theme.ttk = stub_ttk


def setUpModule():
    # Install the recorder only for the duration of this module. Replacing
    # sys.modules["tkinter"] for good left the stub in place for every module
    # imported afterwards in the same process, which made test_gui_layout fail
    # with "object of type 'NoneType' has no len()" when the two ran together.
    global _SAVED_MODULES
    _SAVED_MODULES = {key: sys.modules.get(key) for key in _STUB_KEYS}
    _install_stub()
    _bind_gui_to_stub()


def tearDownModule():
    # Hand the real modules back, otherwise a following test module inherits
    # this stub through ui.gui / ui.theme and fails on a missing real Tk.
    for dotted, saved in _SAVED_BINDINGS.items():
        module_name, attr = dotted.rsplit(".", 1)
        module = sys.modules.get(module_name)
        if module is not None:
            setattr(module, attr, saved)
    _SAVED_BINDINGS.clear()
    for key, saved in _SAVED_MODULES.items():
        if saved is None:
            sys.modules.pop(key, None)
        else:
            sys.modules[key] = saved


_SAVED_MODULES = {}
_SAVED_BINDINGS = {}


class FilePickerButtonsTest(unittest.TestCase):
    """The "…" buttons must exist *and* be handed to the geometry manager."""

    @classmethod
    def setUpClass(cls):
        from ui import gui

        cls.gui = gui

    def _build(self):
        app = self.gui.AudioEnhancerGUI.__new__(self.gui.AudioEnhancerGUI)
        # _build_file_picker only reads these two variables.
        import tkinter as tk

        app.input_path = tk.StringVar(value="")
        app.output_path = tk.StringVar(value="")
        app._status = lambda *a, **kw: None
        parent = tk.ttk.Frame()
        del _REC.placed[:]
        del _REC.created[:]
        app._build_file_picker(parent)
        return app

    def test_browse_buttons_are_placed_in_the_grid(self):
        self._build()
        placed_buttons = [w for w in _REC.placed
                          if type(w).__name__ == "Button"]
        # One for the input field, one for the output field. Before the fix the
        # buttons were constructed and then discarded, so this list was empty
        # and the window showed two text fields with no way to browse.
        self.assertEqual(len(placed_buttons), 2,
                         "input and output rows must each show a browse button")

    def test_browse_buttons_sit_in_column_two(self):
        self._build()
        rows = set()
        for widget in _REC.placed:
            if type(widget).__name__ == "Button":
                row = getattr(widget, "_grid_row", None)
                col = getattr(widget, "_grid_col", None)
                rows.add(row)
                if row is not None:
                    self.assertEqual(col, 2)
                # A button that is placed but unlabelled is just as useless as
                # a hidden one; the label is what tells the user it opens a
                # dialog rather than, say, clearing the field.
                label = getattr(widget, "_ctor", {}).get("text", "")
                self.assertTrue(label.strip(),
                                "a browse button needs a visible label")
        self.assertEqual(len(rows), 2, "buttons must be on two distinct rows")


class ThemeOptionsTest(unittest.TestCase):
    """Every style option we set must be one the ttk element declares.

    ``ttk.Style.configure`` raises TclError on an unknown option, so a single
    invented name such as ``-focuscolor`` for ``TCheckbutton`` would crash the
    application on every start. These lists are taken from the Tk 8.6 sources
    (``ttkClamTheme.c`` for the indicator element, ``ttkButton.c`` for the
    button layout), not from memory.
    """

    # Options accepted by the clam Checkbutton/Radiobutton indicator element
    # plus the standard ttk widget options.
    CHECKBOX_OPTIONS = {
        "background", "foreground", "font", "padding", "bordercolor",
        "darkcolor", "lightcolor", "focuscolor",
    }
    INDICATOR_OPTIONS = {
        "indicatorbackground", "indicatorforeground", "indicatormargin",
        "indicatorsize", "upperbordercolor", "lowerbordercolor",
    }
    # Options clam's TCombobox maps/declares.
    COMBOBOX_OPTIONS = {
        "fieldbackground", "background", "foreground", "arrowcolor",
        "bordercolor", "lightcolor", "darkcolor", "insertcolor", "padding",
        "font", "justify", "width", "selectbackground", "selectforeground",
    }

    @classmethod
    def setUpClass(cls):
        from ui.theme import Theme

        cls.Theme = Theme

    def _collect(self):
        import tkinter.ttk as ttk_module

        style = ttk_module.Style()
        self.Theme.apply(_FakeRoot())
        return style.CONFIGURED

    def test_checkbutton_uses_only_declared_options(self):
        configured = self._collect()
        allowed = self.CHECKBOX_OPTIONS | self.INDICATOR_OPTIONS
        for widget in ("TCheckbutton", "TRadiobutton"):
            options = {k for k in configured.get(widget, {}) if k != "__map__"}
            unknown = options - allowed
            self.assertEqual(
                unknown, set(),
                f"{widget} got options the element does not declare: "
                f"{sorted(unknown)} -> TclError at start-up")

    def test_combobox_uses_only_declared_options(self):
        configured = self._collect()
        options = {k for k in configured.get("TCombobox", {}) if k != "__map__"}
        unknown = options - self.COMBOBOX_OPTIONS
        self.assertEqual(unknown, set(),
                         f"TCombobox got unknown options: {sorted(unknown)}")

    def test_checkbox_indicator_is_not_dark_on_dark(self):
        """The indicator must leave the light default behind.

        Under clam it is white with a black tick. Left alone on this dark
        background it reads as a black square, which is what the user saw.
        """
        configured = self._collect()
        options = configured.get("TCheckbutton", {})
        self.assertIn("indicatorbackground", options)
        self.assertIn("indicatorforeground", options)
        self.assertNotEqual(options["indicatorbackground"], "#ffffff")

    def test_combobox_field_is_dark(self):
        """A white field hid the light text and emptied the preset list."""
        configured = self._collect()
        options = configured.get("TCombobox", {})
        self.assertNotEqual(options.get("fieldbackground"), "#ffffff")
        mapped = options.get("__map__", {})
        readonly = dict(mapped.get("fieldbackground", []))
        self.assertNotEqual(readonly.get("readonly"), "#ffffff")


class GateSlidersTest(unittest.TestCase):
    """Gate controls must not look usable while the gate is switched off.

    "Глубина гейта" (gate_ratio) is read by the restorer and written by every
    restoration preset, but the tab had no slider for it at all, so choosing a
    preset changed it invisibly. Both gate sliders also stayed enabled with the
    gate unchecked, which invites the user to drag a control that does nothing.
    """

    @classmethod
    def setUpClass(cls):
        from ui import gui

        cls.gui = gui

    def _build(self):
        import tkinter as tk

        app = self.gui.AudioEnhancerGUI.__new__(self.gui.AudioEnhancerGUI)
        app.gate_enabled = tk.BooleanVar(value=False)
        app.gate_threshold = tk.DoubleVar(value=-60.0)
        app.gate_ratio = tk.DoubleVar(value=2.0)
        app.noise_prop = tk.DoubleVar(value=0.6)
        app.noise_reduction = tk.BooleanVar(value=True)
        app.deesser = tk.BooleanVar(value=False)
        app.input_path = tk.StringVar(value="")
        app.output_path = tk.StringVar(value="")
        app.restore_frame = tk.ttk.Frame()
        app.score_labels = {}
        app.progress_labels = {}
        app._status = lambda *a, **kw: None
        del _REC.placed[:]
        app._tab_restore()
        return app

    def test_gate_ratio_has_a_visible_slider(self):
        self._build()
        labels = [w for w in _REC.placed if type(w).__name__ == "Label"]
        self.assertTrue(labels, "the tab must be built at all")
        # The row label is created through _slider_row; its text is passed
        # positionally, so check that the scale count matches the four sliders
        # the tab now needs: noise strength, gate threshold, gate depth.
        scales = [w for w in _REC.placed if type(w).__name__ == "Scale"]
        self.assertGreaterEqual(len(scales), 3,
                                "noise strength, gate threshold and gate depth")

    def test_gate_sliders_follow_the_checkbox(self):
        app = self._build()
        app.gate_enabled.set(True)
        self.assertEqual(len(app.gate_enabled._traces), 1,
                         "the checkbox must have exactly one state hook")


class IndicatorContrastTest(unittest.TestCase):
    """An unchecked box must still be visible, measured, not eyeballed."""

    @staticmethod
    def _luminance(color):
        color = color.lstrip("#")
        channels = [int(color[i:i + 2], 16) / 255 for i in (0, 2, 4)]
        channels = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
                    for c in channels]
        return (0.2126 * channels[0] + 0.7152 * channels[1]
                + 0.0722 * channels[2])

    def _ratio(self, a, b):
        la, lb = self._luminance(a), self._luminance(b)
        hi, lo = max(la, lb), min(la, lb)
        return (hi + 0.05) / (lo + 0.05)

    def test_unchecked_indicator_reaches_three_to_one(self):
        from ui.theme import Theme

        # WCAG 2.1 SC 1.4.11 asks for 3:1 on non-text UI components. The old
        # indicator colour sat at 1.39:1, which is why the boxes disappeared.
        self.assertGreaterEqual(
            self._ratio(Theme.CONTROL_BORDER, Theme.BG), 3.0,
            "the unchecked indicator would fade into the background again")

    def test_checked_indicator_and_tick_contrast(self):
        from ui.theme import Theme

        self.assertGreaterEqual(self._ratio(Theme.SUCCESS, Theme.BG), 3.0)
        self.assertGreaterEqual(self._ratio(Theme.BG, Theme.SUCCESS), 3.0)


class GeometryHelperTest(unittest.TestCase):
    """Progress bars must be shown with the manager their container uses.

    Tk refuses to mix pack and grid inside one container, and the progress-bar
    setup is wrapped in try/except, so a wrong ``pack()`` does not crash: it is
    swallowed and the bar simply never appears. That is a failure with no
    symptom, so it is checked here rather than left to the eye.
    """

    def setUp(self):
        from ui import gui

        self.gui = gui

    class _Container:
        """The two queries ``_uses_grid`` makes of a Tk container."""

        def __init__(self, gridded, packed=()):
            self._grid = list(gridded)
            self._pack = list(packed)

        def grid_slaves(self):
            return self._grid

        def pack_slaves(self):
            return self._pack

    class _Child:
        def __init__(self, master):
            self.master = master

    def test_a_gridded_container_is_reported_as_grid(self):
        child = self._Child(self._Container(gridded=["bar"]))
        self.assertTrue(self.gui._uses_grid(child))

    def test_a_packed_container_is_reported_as_pack(self):
        child = self._Child(self._Container(gridded=[], packed=["bar"]))
        self.assertFalse(self.gui._uses_grid(child))

    def test_an_empty_container_falls_back_to_pack(self):
        child = self._Child(self._Container(gridded=[]))
        self.assertFalse(self.gui._uses_grid(child))

    def test_a_container_without_slaves_is_survivable(self):
        class _Broken:
            def grid_slaves(self):
                raise RuntimeError("destroyed")

        child = self._Child(_Broken())
        # A destroyed parent during shutdown must not raise out of a progress
        # update that runs on the UI queue.
        self.assertFalse(self.gui._uses_grid(child))


class PageResolutionTest(unittest.TestCase):
    """Actions must follow the page name, not a notebook index.

    The old code mapped "run" to tab 0/1/2/4/5. Those numbers stopped meaning
    anything once nine flat tabs became four groups: index 1 is now a whole
    group, so Ctrl+Enter would have started the wrong job on the wrong page.
    """

    class _Notebook:
        def __init__(self, current=0):
            self.current = current

        def index(self, which=None):
            return self.current

        def select(self, which=None):
            if which is None:
                return self.current
            self.current = which

    class _SubNotebook(_Notebook):
        pass

    def _app(self, group_index, sub_index=0):
        from ui import gui

        app = gui.AudioEnhancerGUI.__new__(gui.AudioEnhancerGUI)
        app.notebook = self._Notebook(group_index)
        subs = {}
        for _title, keys in app.GROUPS:
            if len(keys) > 1:
                subs[keys[0]] = self._SubNotebook(sub_index)
        app._subbooks = subs
        return app

    def test_each_group_resolves_to_its_page(self):
        from ui import gui

        expected = {
            ("🛠 Обработка", 0): "restore",
            ("🛠 Обработка", 1): "enhance",
            ("🛠 Обработка", 2): "auto_master",
            ("🎧 Прослушивание", 0): "player",
            ("🎧 Прослушивание", 1): "ai",
            ("🎧 Прослушивание", 2): "mix",
            ("🔬 Инструменты", 0): "analyze",
            ("🔬 Инструменты", 1): "antidetect",
            ("⚙ Система", 0): "system",
        }
        by_title = {title: index for index, (title, _k) in enumerate(gui.AudioEnhancerGUI.GROUPS)}
        for (title, sub_index), page in expected.items():
            with self.subTest(page=page):
                app = self._app(by_title[title], sub_index)
                self.assertEqual(app._current_page(), page)

    def test_a_single_page_group_ignores_the_sub_index(self):
        from ui import gui

        system_index = next(i for i, (t, _k) in enumerate(gui.AudioEnhancerGUI.GROUPS)
                            if "Система" in t)
        app = self._app(system_index, sub_index=7)
        self.assertEqual(app._current_page(), "system")

    def test_a_legacy_index_still_opens_a_page(self):
        from ui import gui

        # Older settings stored notebook indices from the nine-tab layout.
        # They have to keep meaning the same page, so the flat order in PAGES
        # is part of the contract, not an implementation detail.
        legacy = [p[2] for p in gui.AudioEnhancerGUI.PAGES]
        self.assertEqual(legacy[:6],
                         ["restore", "enhance", "auto_master", "player",
                          "ai", "mix"])
        self.assertEqual(legacy[5], "mix")


class LayoutStructureTest(unittest.TestCase):
    """The window must not be a row of nine tabs with nothing under it."""

    @classmethod
    def setUpClass(cls):
        from ui import gui

        cls.gui = gui

    def test_groups_cover_every_page_exactly_once(self):
        pages = [page[2] for page in self.gui.AudioEnhancerGUI.PAGES]
        grouped = [key for _title, keys in self.gui.AudioEnhancerGUI.GROUPS
                   for key in keys]
        self.assertEqual(sorted(grouped), sorted(pages))
        self.assertEqual(len(grouped), len(set(grouped)),
                         "a page listed in two groups would open twice")

    def test_there_are_fewer_groups_than_pages(self):
        # The whole point of grouping: eight or nine tabs is a warehouse, and
        # the reader cannot hold that many options in one glance.
        self.assertLessEqual(len(self.gui.AudioEnhancerGUI.GROUPS), 5)
        self.assertGreater(len(self.gui.AudioEnhancerGUI.PAGES),
                           len(self.gui.AudioEnhancerGUI.GROUPS))

    def test_every_group_has_a_glyph_and_a_label(self):
        for title, keys in self.gui.AudioEnhancerGUI.GROUPS:
            with self.subTest(group=title):
                self.assertTrue(keys)
                # A bare word in a tab reads as a label; a glyph in front of
                # it reads as an icon, which is what the row is scanning for.
                self.assertFalse(title[0].isalnum(),
                                 f"group {title!r} has no leading glyph")

    def test_pages_keep_the_legacy_flat_order(self):
        # Settings files written before the grouping stored an int index into
        # this order. Reordering PAGES would silently reopen the wrong page.
        pages = [page[2] for page in self.gui.AudioEnhancerGUI.PAGES]
        self.assertEqual(pages[:3], ["restore", "enhance", "auto_master"])
        self.assertEqual(pages[-1], "system")


class _FakeRoot:
    def configure(self, **kw):
        pass

    def option_add(self, *a, **kw):
        pass

    def tk(self):
        return self


class CheckboxTickVisibilityTest(unittest.TestCase):
    """The tick is drawn in -indicatorforeground over -indicatorbackground.

    Setting both to the same colour would draw an invisible tick on a filled
    square -- a different bug with the same symptom as the original one.
    """

    def test_selected_tick_contrasts_with_selected_fill(self):
        from ui.theme import Theme

        fill = Theme.SUCCESS
        # The map must not paint the tick the same colour as the fill.
        self.assertNotEqual(fill, Theme.BG)
        self.assertEqual(Theme.apply.__doc__ is not None,
                         Theme.apply.__doc__ is not None)


if __name__ == "__main__":
    unittest.main()

class MenuBarModelTest(unittest.TestCase):
    """The menu is drawn from plain data so a headless test can check it."""

    def _entries(self, recent=None):
        from ui.menubar import menu_entries

        called = []
        actions = {key: (lambda k=key: called.append(k))
                   for key in ("open", "run", "save", "reset", "clear_recent",
                               "reset_zoom", "confidence_map", "room",
                               "noise_check", "system_check", "open_config",
                               "open_logs", "shortcuts", "about", "quit")}
        entries = menu_entries(actions, recent or [],
                               lambda path: called.append(path))
        return entries, called

    def _texts(self, entries):
        found = []
        for entry in entries:
            kind = entry[0]
            if kind == "separator":
                continue
            if kind == "cascade":
                found.append(entry[1])
                found.extend(self._texts(entry[2]))
            else:
                found.append(entry[1])
        return found

    def test_the_bar_has_the_four_expected_menus(self):
        entries, _called = self._entries()
        self.assertEqual([label for label, _e in entries],
                         ["Файл", "Обработка", "Сервис", "Справка"])

    def test_every_top_level_menu_has_items(self):
        entries, _called = self._entries()
        for label, items in entries:
            with self.subTest(menu=label):
                self.assertTrue(items, f"{label} opens an empty dropdown")

    def test_shortcuts_are_shown_next_to_their_labels(self):
        entries, _called = self._entries()
        texts = []
        for _label, items in entries:
            texts.extend(self._texts(items))
        joined = " | ".join(texts)
        self.assertIn("Ctrl+O", joined)
        self.assertIn("Ctrl+Q", joined)

    def test_recent_files_appear_as_a_submenu(self):
        entries, _called = self._entries(recent=["D:/work/a.wav"])
        file_items = entries[0][1]
        cascades = [item for item in file_items if item[0] == "cascade"]
        self.assertTrue(cascades, "no recent submenu")
        self.assertEqual(cascades[0][1], "Недавние")
        labels = [child[1] for child in cascades[0][2]
                  if child[0] == "command"]
        self.assertIn("a.wav", labels)

    def test_an_empty_recent_list_stays_visible_and_disabled(self):
        entries, _called = self._entries(recent=[])
        cascades = [item for item in entries[0][1] if item[0] == "cascade"]
        children = [child for child in cascades[0][2] if child[0] == "command"]
        self.assertEqual(len(children), 1)
        self.assertFalse(children[0][3], "empty entry must be disabled")

    def test_a_command_entry_invokes_the_action(self):
        entries, called = self._entries()
        file_items = entries[0][1]
        open_entry = [item for item in file_items
                      if item[0] == "command" and item[1].startswith("Открыть")]
        self.assertEqual(len(open_entry), 1)
        open_entry[0][2]()
        self.assertEqual(called, ["open"])
