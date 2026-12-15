"""Menu bar and keyboard shortcuts.

The window had no menu at all and a single shortcut (``Ctrl+Shift+C`` inside
the stem log), so every action required finding the right tab and the right
button. This module builds the menu and binds the accelerators in one place,
which also makes the full list of shortcuts readable in a single function
instead of being scattered across 2500 lines of GUI code.
"""

from __future__ import annotations

import os
import sys
from typing import Callable, Dict, List

try:  # tkinter is absent in headless CI; the pure helpers stay importable.
    import tkinter as tk
    from tkinter import ttk
except Exception:  # pragma: no cover - depends on the interpreter build
    tk = None
    ttk = None

__all__ = [
    "SHORTCUTS",
    "build_menubar",
    "build_menubar_custom",
    "menu_style",
    "menu_entries",
    "menu_state",
    "recent_submenu",
    "bind_shortcuts",
    "shortcut_text",
    "format_shortcut",
    "CustomMenuBar",
]


def menu_style(theme) -> dict:
    """Keyword arguments that paint a Tk menu in the app's dark theme.

    These are all declared by tkMenu.c (-background, -foreground,
    -activebackground, -activeforeground, -activeborderwidth, -borderwidth,
    -font), so none of them can raise TclError; ``-selectcolor`` is absent
    because it only applies to check/radio entries.

    Important: on Windows (and macOS) ``tk.Menu`` is drawn by the system and
    these colours are ignored. That is not a guess -- a real screenshot from
    the Windows runner showed the bar still white after this had been applied.
    It is why the window now uses ``CustomMenuBar`` (ttk widgets, painted by
    Tk) and this function is kept only for the fallback path.
    """
    return dict(
        background=theme.SURFACE,
        foreground=theme.FG,
        activebackground=theme.ACCENT,
        activeforeground="#ffffff",
        activeborderwidth=0,
        borderwidth=0,
        relief="flat",
        font=("Segoe UI", 10),
    )


def format_shortcut(combo: str) -> str:
    """Render a Tk event sequence the way the menu should show it.

    Tk uses ``<Control-o>``; users expect ``Ctrl+O`` (``⌘O`` on macOS). Showing
    the raw event string in a menu looks broken, so the label is rewritten.
    """
    mac = sys.platform == "darwin"
    text = combo.strip("<>")
    parts = text.split("-")
    rendered = []
    for part in parts:
        lowered = part.lower()
        if lowered in ("control", "ctrl"):
            rendered.append("⌘" if mac else "Ctrl")
        elif lowered == "command":
            rendered.append("⌘")
        elif lowered == "shift":
            rendered.append("⇧" if mac else "Shift")
        elif lowered == "alt":
            rendered.append("⌥" if mac else "Alt")
        else:
            rendered.append(part.upper())
    separator = "" if mac else "+"
    return separator.join(rendered)


# Ordered so the help window lists them in a sensible sequence.
SHORTCUTS: Dict[str, str] = {
    "<Control-o>": "Открыть файл",
    "<Control-s>": "Сохранить как… (выбрать файл результата и запустить)",
    "<Control-Return>": "Запустить обработку на активной вкладке",
    "<Control-Shift-z>": "Сбросить настройки активной вкладки",
    "<Control-comma>": "Открыть папку с настройками",
    "<Control-0>": "Сбросить масштаб графика",
    "<Control-q>": "Выход",
    "<F1>": "Список горячих клавиш",
    "<F5>": "Проверка системы",
    "<F10>": "Открыть меню с клавиатуры",
}


def shortcut_text() -> str:
    """Return the shortcut list as aligned plain text for a dialog."""
    width = max(len(format_shortcut(combo)) for combo in SHORTCUTS)
    lines = [
        f"{format_shortcut(combo).ljust(width)}   {description}"
        for combo, description in SHORTCUTS.items()
    ]
    return "\n".join(lines)


# Single-key accelerators (F1, F5) are safe everywhere. Combinations with
# Ctrl are not: Ctrl+Z must undo text inside an entry, and Ctrl+S must not
# start processing while the user is typing a path.
_TEXT_SAFE_KEYS = {"F1", "F2", "F5", "F9", "F12"}


def _is_typing(widget) -> bool:
    """True when ``widget`` is a text field the user may be editing."""
    try:
        klass = str(widget.winfo_class())
    except Exception:
        return False
    return klass in ("Entry", "TEntry", "Text", "Spinbox", "TSpinbox", "Combobox",
                     "TCombobox")


def bind_shortcuts(root, commands: Dict[str, Callable[[], None]]) -> List[str]:
    """Bind accelerators on ``root``; return the ones that were installed.

    ``commands`` maps an event sequence to a callable. A binding that raises
    ``tk.TclError`` (unsupported key on that platform) is skipped instead of
    aborting startup, and the caller gets the list that did install.
    """
    installed = []
    for combo, callback in commands.items():
        single_key = combo.strip("<>") in _TEXT_SAFE_KEYS

        def handler(event, fn=callback, global_key=single_key):
            if not global_key and _is_typing(getattr(event, "widget", None)):
                # Let the entry handle the key: undo there, not a tab reset.
                return None
            fn()
            return "break"

        try:
            root.bind_all(combo, handler)
        except (tk.TclError, AttributeError):
            # A stubbed Tk in tests has no bind_all; the shortcut is cosmetic.
            continue
        installed.append(combo)
    return installed


# Pages whose "Запустить" button in the bottom bar actually does something,
# and the ones that can ask for a destination file. Kept next to the menu so
# both the menu and the action bar agree on what is available.
RUN_PAGES = ("restore", "enhance", "auto_master", "ai", "mix", "analyze",
             "antidetect")
SAVE_PAGES = ("restore", "enhance", "auto_master", "mix", "antidetect")
RESET_PAGES = ("restore", "enhance")


def menu_state(page, busy=False, can_stop=False, has_file=True,
               has_result=True):
    """What the menu should enable while ``page`` is open.

    The menu used to list "Запустить" and "Сохранить" on every tab and only
    wrote a grey status line when the page had no such action. Greying out an
    item the page cannot perform is the honest version: the user sees what is
    possible before clicking instead of after.
    """
    return {
        "can_run": page in RUN_PAGES,
        "can_save": page in SAVE_PAGES,
        "can_reset": page in RESET_PAGES,
        "busy": bool(busy),
        "can_stop": bool(can_stop),
        "has_file": bool(has_file),
        "has_result": bool(has_result),
    }


def _with_accel(text: str, combo: str) -> str:
    """Append the rendered shortcut to a label, when one is registered."""
    return f"{text}    {format_shortcut(combo)}" if combo in SHORTCUTS else text


def recent_submenu(recent_files, on_open_recent, clear_recent):
    """Entries of the "Недавние" submenu: file name and its folder."""
    recent = [path for path in (recent_files or []) if path]
    if not recent:
        return [("command", "Пока пусто — откройте файл", None, False)]
    entries = []
    for path in recent:
        folder = os.path.dirname(path)
        label = os.path.basename(path)
        if folder:
            label = f"{label}  —  {folder}"
        entries.append(("command", label,
                        (lambda item=path: on_open_recent(item))
                        if on_open_recent else None, True))
    entries.append(("separator",))
    entries.append(("command", "Очистить список", clear_recent, True))
    return entries


def menu_entries(actions, recent_files=None, on_open_recent=None, state=None):
    """The whole menu as plain data, so both builders draw the same thing.

    ``state`` carries what the menu should grey out; the menu is rebuilt
    whenever the page or the busy flag changes, so it never offers an action
    the current tab cannot perform:

    * ``can_run``   — the page has a run action;
    * ``can_save``  — the page can pick a destination file;
    * ``can_reset`` — the page has defaults to return to;
    * ``busy``      — a task is running (run/save are greyed);
    * ``can_stop``  — a running task can actually be stopped;
    * ``has_file``  — a file is selected, so analysis tools apply;
    * ``has_result`` — a result has been saved, so its folder exists.
    """
    state = state or {}
    busy = bool(state.get("busy", False))
    can_run = state.get("can_run", True) and not busy
    can_save = state.get("can_save", True) and not busy
    can_reset = state.get("can_reset", True) and not busy
    can_stop = bool(state.get("can_stop", False)) and busy
    has_file = state.get("has_file", True)
    has_result = state.get("has_result", True)
    can_check = not busy

    file_entries = [
        ("command", _with_accel("Открыть файл…", "<Control-o>"),
         actions.get("open"), True),
        ("cascade", "Недавние",
         recent_submenu(recent_files, on_open_recent,
                        actions.get("clear_recent"))),
        ("command", "Открыть папку с результатом",
         actions.get("open_result"), has_result),
        ("separator",),
        ("command", _with_accel("Выход", "<Control-q>"),
         actions.get("quit"), True),
    ]

    # Named "Запуск", not "Обработка": the tab group is already called
    # "Обработка", and a menu of the same name that does not open that tab
    # was a false promise. These items act on the page that is open.
    run_entries = [
        ("command", _with_accel("Запустить на этой вкладке", "<Control-Return>"),
         actions.get("run"), can_run),
        ("command", _with_accel("Сохранить как…", "<Control-s>"),
         actions.get("save"), can_save),
        ("separator",),
        ("command", "Остановить задачу", actions.get("stop"), can_stop),
        ("separator",),
        ("command", _with_accel("Сбросить настройки вкладки",
                                "<Control-Shift-z>"),
         actions.get("reset"), can_reset),
    ]

    tools_entries = [
        ("command", "Карта уверенности — что доказано шумом…",
         actions.get("confidence_map"), has_file and can_check),
        ("command", "Комната: измерить и убрать эхо…",
         actions.get("room"), has_file and can_check),
        ("command", "Шум: проверка двумя способами…",
         actions.get("noise_check"), has_file and can_check),
        ("separator",),
        ("command", _with_accel("Сбросить масштаб графика", "<Control-0>"),
         actions.get("reset_zoom"), True),
    ]

    service_entries = [
        ("command", _with_accel("Проверка системы", "<F5>"),
         actions.get("system_check"), can_check),
        ("separator",),
        ("command", _with_accel("Открыть папку с настройками",
                                "<Control-comma>"),
         actions.get("open_config"), True),
        ("command", "Открыть папку с логами", actions.get("open_logs"), True),
    ]

    help_entries = [
        ("command", _with_accel("Горячие клавиши", "<F1>"),
         actions.get("shortcuts"), True),
        ("command", "О программе", actions.get("about"), True),
    ]

    return [
        ("Файл", file_entries),
        ("Запуск", run_entries),
        ("Инструменты", tools_entries),
        ("Сервис", service_entries),
        ("Справка", help_entries),
    ]


def build_menubar(root, actions, recent_files=None, on_open_recent=None,
                  theme=None, state=None):
    """Native tk.Menu fallback, drawn from the same data as the custom bar.

    It used to repeat every label by hand, so a change to one builder could
    silently disagree with the other. Now it only renders ``menu_entries``.
    """
    if theme is None:
        from ui.theme import Theme as theme  # tests stub tkinter
    style = menu_style(theme)
    menubar = tk.Menu(root, **style)
    for label, entries in menu_entries(actions, recent_files,
                                       on_open_recent, state):
        submenu = tk.Menu(menubar, tearoff=0, **style)
        _fill_native(submenu, entries, style)
        menubar.add_cascade(label=label, menu=submenu)
    try:
        root.config(menu=menubar)
    except tk.TclError:
        pass
    return menubar


def _fill_native(menu, entries, style):
    for entry in entries:
        kind = entry[0]
        if kind == "separator":
            menu.add_separator()
        elif kind == "cascade":
            _, text, sub_entries = entry
            sub = tk.Menu(menu, tearoff=0, **style)
            _fill_native(sub, sub_entries, style)
            menu.add_cascade(label=text, menu=sub)
        else:
            _, text, command, enabled = entry
            menu.add_command(
                label=text, command=command,
                state=(tk.NORMAL if enabled else tk.DISABLED))


# ─────────────────────────────────────────────
#  Custom menu bar
# ─────────────────────────────────────────────
# tk.Menu is drawn by the system on Windows and macOS: its colour options are
# ignored there, so the bar stayed a white strip across the top of a dark
# window no matter what was configured. That was verified on a real Windows
# screenshot after menu_style() had been added -- the options were correct and
# still had no effect, because the widget is not painted by Tk.
#
# A ttk frame with buttons, and a borderless Toplevel per dropdown, is painted
# by Tk itself on every platform and follows the theme. The classic tk.Menu
# stays in build_menubar() as a fallback for headless runs and older Tk builds.

_MENU_ITEM_STYLE = "MenuItem.TButton"


class CustomMenuBar:
    """A themed, keyboard-reachable menu bar made of ttk widgets.

    Entries are the data produced by ``menu_entries``: ``("command", text,
    callable, enabled)``, ``("separator",)`` or ``("cascade", text,
    [entries...])``.

    The keyboard model is the one every desktop menu has: F10 opens the first
    menu, Left/Right walks the top row, Down/Up walks the items, Right/Enter
    opens a submenu, Escape closes one level. The handlers are installed once
    and return ``None`` while no menu is open, so they never steal a key from
    the focused widget.
    """

    def __init__(self, root, theme):
        self.root = root
        self.theme = theme
        self.frame = ttk.Frame(root, style="MenuBar.TFrame")
        self._menus = []            # [[label, entries, button], ...]
        self._popup = None          # open dropdown Toplevel
        self._subpopup = None       # open submenu Toplevel
        self._open_index = None
        self._items = []            # rows of the open dropdown
        self._focus_index = None
        self._sub_items = []
        self._sub_focus = None
        self._sub_row = None        # cascade row the open submenu belongs to
        self._click_binding = None
        self._keys_bound = False

    # -- construction -----------------------------------------------------
    def add_menu(self, label, entries):
        self._menus.append([label, entries, None])

    def build(self):
        for index, entry in enumerate(self._menus):
            button = ttk.Button(self.frame, text=entry[0], style="Menu.TButton",
                                takefocus=False,
                                command=lambda i=index: self._toggle(i))
            button.pack(side=tk.LEFT)
            button.bind("<Enter>", lambda _e, i=index: self._hover(i))
            entry[2] = button
        self._bind_keys()
        return self.frame

    def refresh(self, menus):
        """Replace the contents and repaint, e.g. when the page changed."""
        self.close()
        for child in list(self.frame.winfo_children()):
            child.destroy()
        self._menus = [[label, entries, None] for label, entries in menus]
        self.build()
        return self.frame

    # -- keyboard ---------------------------------------------------------
    def _bind_keys(self):
        if self._keys_bound:
            return
        mapping = {
            "<F10>": self._on_f10,
            "<Escape>": self._on_escape,
            "<Down>": lambda _e: self._move(1),
            "<Up>": lambda _e: self._move(-1),
            "<Right>": self._on_right,
            "<Left>": self._on_left,
            "<Return>": self._on_return,
            "<KP_Enter>": self._on_return,
        }
        installed = 0
        for sequence, handler in mapping.items():
            try:
                self.root.bind_all(sequence, handler, add="+")
                installed += 1
            except Exception:
                continue
        self._keys_bound = installed > 0

    def _menu_open(self):
        return self._popup is not None

    def _on_f10(self, _event=None):
        if not self._menu_open():
            try:
                self._open(0, focus=0)
            except Exception:
                return None
            return "break"
        self.close()
        try:
            self.frame.focus_set()
        except Exception:
            pass
        return "break"

    def _on_escape(self, _event=None):
        if not self._menu_open():
            return None
        if self._subpopup is not None:
            self._close_submenu()
        else:
            self.close()
        return "break"

    def _on_right(self, _event=None):
        if not self._menu_open():
            return None
        if (self._subpopup is None and self._focus_index is not None
                and self._focus_index < len(self._items)
                and self._items[self._focus_index][0] == "cascade"):
            self._open_submenu_at(self._focus_index, focus=0)
            return "break"
        if self._subpopup is not None:
            return "break"
        if self._open_index is not None:
            count = len(self._menus)
            self._open((self._open_index + 1) % count, focus=0)
        return "break"

    def _on_left(self, _event=None):
        if not self._menu_open():
            return None
        if self._subpopup is not None:
            self._close_submenu()
            return "break"
        if self._open_index is not None:
            count = len(self._menus)
            self._open((self._open_index - 1) % count, focus=0)
        return "break"

    def _on_return(self, _event=None):
        if not self._menu_open():
            return None
        if self._subpopup is not None and self._sub_focus is not None:
            kind, widget, _payload = self._sub_items[self._sub_focus]
            if kind == "command":
                self._invoke(widget)
                self.close()
            return "break"
        if (self._focus_index is not None
                and self._focus_index < len(self._items)):
            kind, widget, _payload = self._items[self._focus_index]
            if kind == "cascade":
                self._open_submenu_at(self._focus_index, focus=0)
            else:
                self._invoke(widget)
                self.close()
        return "break"

    def _move(self, step):
        if not self._menu_open():
            return None
        which = "sub" if self._subpopup is not None else "top"
        items = self._sub_items if which == "sub" else self._items
        rows = [i for i, row in enumerate(items) if row[0] == "command"]
        if not rows:
            return "break"
        current = self._sub_focus if which == "sub" else self._focus_index
        if current is None or current not in rows:
            target = rows[0]
        else:
            target = rows[(rows.index(current) + step) % len(rows)]
        if which == "sub":
            self._focus_sub(target)
        else:
            self._focus(target)
        return "break"

    # -- opening and closing ----------------------------------------------
    def _toggle(self, index):
        if self._open_index == index and self._popup is not None:
            self.close()
        else:
            self._open(index)

    def _hover(self, index):
        if self._open_index is not None and self._open_index != index:
            self._open(index)

    def close(self):
        self._close_submenu()
        if self._popup is not None:
            try:
                self._popup.destroy()
            except Exception:
                pass
            self._popup = None
        if self._open_index is not None:
            self._style_button(self._open_index, False)
        self._open_index = None
        self._items = []
        self._focus_index = None
        if self._click_binding is not None:
            try:
                self.root.unbind("<Button-1>", self._click_binding)
            except Exception:
                pass
            self._click_binding = None

    def _close_submenu(self):
        if self._subpopup is not None:
            try:
                self._subpopup.destroy()
            except Exception:
                pass
            self._subpopup = None
        self._sub_items = []
        self._sub_focus = None
        self._sub_row = None

    def _style_button(self, index, active):
        try:
            button = self._menus[index][2]
            if button is not None:
                button.configure(style=("MenuOn.TButton" if active
                                        else "Menu.TButton"))
        except Exception:
            pass

    def _open(self, index, focus=None):
        """Open the dropdown of the top-level menu ``index``.

        ``focus`` is the row to highlight (keyboard opening uses 0); None
        means mouse opening, where hover alone highlights.
        """
        self._destroy_popups()
        if not (0 <= index < len(self._menus)):
            return
        _label, entries, button = self._menus[index]
        self._open_index = index
        self._style_button(index, True)

        popup = tk.Toplevel(self.root)
        popup.wm_overrideredirect(True)
        popup.configure(bg=self.theme.BORDER)
        try:
            popup.attributes("-topmost", True)
        except Exception:
            pass
        self._popup = popup

        body = ttk.Frame(popup, style="Menu.TFrame", padding=(6, 6))
        body.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)
        self._items = []
        self._focus_index = None
        self._fill(body, entries, self._items)

        # A click anywhere outside the bar's own buttons closes the menu.
        # Clicks on the buttons are left alone: their own command toggles, and
        # closing here too would make a second click reopen instead of close.
        self._click_binding = self.root.bind("<Button-1>",
                                             self._on_root_click, add="+")

        try:
            popup.update_idletasks()
            x = button.winfo_rootx()
            y = button.winfo_rooty() + button.winfo_height() + 2
            popup.geometry(f"+{x}+{y}")
        except Exception:
            pass
        if focus is not None:
            self._focus(focus)

    def _destroy_popups(self):
        self._close_submenu()
        if self._popup is not None:
            try:
                self._popup.destroy()
            except Exception:
                pass
            self._popup = None
            if self._open_index is not None:
                self._style_button(self._open_index, False)
            self._open_index = None
            self._items = []
            self._focus_index = None
            if self._click_binding is not None:
                try:
                    self.root.unbind("<Button-1>", self._click_binding)
                except Exception:
                    pass
                self._click_binding = None

    def _fill(self, parent, entries, target):
        for entry in entries:
            kind = entry[0]
            if kind == "separator":
                ttk.Frame(parent, style="MenuSep.TFrame", height=1).pack(
                    fill=tk.X, pady=4)
                continue
            if kind == "cascade":
                _, text, sub_entries = entry
                widget = ttk.Button(parent, text=f"{text}  ▸",
                                    style=_MENU_ITEM_STYLE, takefocus=False)
                widget.pack(fill=tk.X)
                index = len(target)
                target.append(("cascade", widget, sub_entries))
                widget.bind("<Enter>", lambda _e, i=index: self._on_sub_hover(i))
                widget.bind("<ButtonRelease-1>",
                            lambda _e, i=index: self._open_submenu_at(i))
                continue
            _, text, command, enabled = entry
            widget = ttk.Button(parent, text=text, style=_MENU_ITEM_STYLE,
                                takefocus=False,
                                state=(tk.NORMAL if enabled else tk.DISABLED))
            widget.pack(fill=tk.X)
            if enabled and command is not None:
                widget.configure(command=lambda fn=command: self._run(fn))
            if enabled:
                index = len(target)
                target.append(("command", widget, command))
                widget.bind("<Enter>",
                            lambda _e, i=index: self._on_item_hover(i))
            else:
                widget.bind("<Enter>", lambda _e: self._clear_row_focus())

    def _run(self, fn):
        self.close()
        try:
            fn()
        except Exception:
            pass

    # -- hover ------------------------------------------------------------
    def _clear_row_focus(self):
        self._close_submenu()
        if self._focus_index is not None:
            self._highlight(self._items, self._focus_index, None)
            self._focus_index = None

    def _on_item_hover(self, row):
        self._close_submenu()
        self._focus(row)

    def _on_sub_hover(self, row):
        # Re-open when the pointer moves to a different cascade: the old code
        # returned whenever any submenu was open, so the first "Недавние"
        # stayed on screen while hovering its neighbour.
        if self._subpopup is not None and self._sub_row == row:
            return
        self._open_submenu_at(row)

    # -- submenu ----------------------------------------------------------
    def _open_submenu_at(self, row, focus=None):
        if not (0 <= row < len(self._items)):
            return
        kind, widget, payload = self._items[row]
        if kind != "cascade":
            return
        self._close_submenu()
        popup = tk.Toplevel(self.root)
        popup.wm_overrideredirect(True)
        popup.configure(bg=self.theme.BORDER)
        try:
            popup.attributes("-topmost", True)
        except Exception:
            pass
        self._subpopup = popup
        body = ttk.Frame(popup, style="Menu.TFrame", padding=(6, 6))
        body.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)
        self._sub_items = []
        self._sub_focus = None
        self._sub_row = row
        self._fill(body, payload, self._sub_items)
        try:
            popup.update_idletasks()
            x = widget.winfo_rootx() + widget.winfo_width()
            y = widget.winfo_rooty() - 6
            popup.geometry(f"+{x}+{y}")
        except Exception:
            pass
        if focus is not None:
            self._focus_sub(focus)

    # -- focus ------------------------------------------------------------
    def _focus(self, index):
        if not (0 <= index < len(self._items)) or index == self._focus_index:
            return
        self._highlight(self._items, self._focus_index, index)
        self._focus_index = index

    def _focus_sub(self, index):
        if not (0 <= index < len(self._sub_items)) or index == self._sub_focus:
            return
        self._highlight(self._sub_items, self._sub_focus, index)
        self._sub_focus = index

    @staticmethod
    def _highlight(items, old, new):
        for position in (old, new):
            if position is None or not (0 <= position < len(items)):
                continue
            widget = items[position][1]
            try:
                if position == new:
                    widget.state(["active"])
                else:
                    widget.state(["!active"])
            except Exception:
                pass

    def _invoke(self, widget):
        try:
            widget.invoke()
        except Exception:
            pass

    # -- clicks outside ---------------------------------------------------
    def _on_root_click(self, event):
        if self._popup is None:
            return
        widget = getattr(event, "widget", None)
        try:
            if widget is not None and self._bar_contains(widget):
                return
        except Exception:
            pass
        self.close()

    def _bar_contains(self, widget):
        """True for the bar, its buttons and the open popup windows.

        Clicks inside a popup must not close it on press: ttk buttons invoke
        their command on release, and destroying the popup at press would
        swallow the click that was meant to run the item.
        """
        here = widget
        while here is not None:
            if here is self.frame or here is self._popup or here is self._subpopup:
                return True
            for _label, _entries, button in self._menus:
                if button is here:
                    return True
            here = getattr(here, "master", None)
        return False


def build_menubar_custom(root, actions, recent_files=None,
                         on_open_recent=None, theme=None, state=None):
    """Build the themed menu bar and return the ``CustomMenuBar``."""
    if theme is None:
        from ui.theme import Theme as theme
    bar = CustomMenuBar(root, theme)
    for label, entries in menu_entries(actions, recent_files,
                                       on_open_recent, state):
        bar.add_menu(label, entries)
    bar.build()
    return bar
