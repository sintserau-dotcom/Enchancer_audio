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
from typing import Callable, Dict, List, Optional

try:  # tkinter is absent in headless CI; the pure helpers stay importable.
    import tkinter as tk
    from tkinter import ttk
except Exception:  # pragma: no cover - depends on the interpreter build
    tk = None
    ttk = None

__all__ = [
    "SHORTCUTS",
    "build_menubar",
    "menu_style",
    "bind_shortcuts",
    "shortcut_text",
    "format_shortcut",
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
    "<Control-s>": "Сохранить с текущими настройками",
    "<Control-Return>": "Запустить обработку на активной вкладке",
    "<Control-z>": "Сбросить настройки активной вкладки",
    "<Control-comma>": "Настройки (папка сохранения)",
    "<Control-0>": "Сбросить масштаб графика",
    "<Control-q>": "Выход",
    "<F1>": "Список горячих клавиш",
    "<F5>": "Проверка системы",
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


def build_menubar(root, actions: Dict[str, Callable[[], None]],
                  recent_files: Optional[List[str]] = None,
                  on_open_recent: Optional[Callable[[str], None]] = None,
                  theme=None):
    """Create and attach the menu bar, returning it.

    ``actions`` uses flat keys (``"open"``, ``"quit"``, ``"about"`` ...), so the
    GUI only has to provide callables and stays free of menu plumbing.
    """
    if theme is None:
        from ui.theme import Theme as theme  # local import: tests stub tkinter
    style = menu_style(theme)
    menubar = tk.Menu(root, **style)

    def accel(combo: str) -> str:
        return format_shortcut(combo) if combo in SHORTCUTS else ""

    file_menu = tk.Menu(menubar, tearoff=0, **style)
    file_menu.add_command(label="Открыть файл…",
                          accelerator=accel("<Control-o>"),
                          command=actions.get("open"))
    recent_menu = tk.Menu(file_menu, tearoff=0, **style)
    recent = [path for path in (recent_files or []) if path]
    if recent:
        for path in recent:
            # Show the file name with its folder, so two files with the same
            # name in different projects are still distinguishable.
            label = os.path.basename(path)
            folder = os.path.dirname(path)
            if folder:
                label = f"{label}   —   {folder}"
            recent_menu.add_command(
                label=label,
                command=(lambda item=path: on_open_recent(item))
                if on_open_recent else None,
            )
        recent_menu.add_separator()
        recent_menu.add_command(label="Очистить список",
                                command=actions.get("clear_recent"))
    else:
        recent_menu.add_command(label="Пусто", state=tk.DISABLED)
    file_menu.add_cascade(label="Недавние", menu=recent_menu)
    file_menu.add_separator()
    file_menu.add_command(label="Выход", accelerator=accel("<Control-q>"),
                          command=actions.get("quit"))
    menubar.add_cascade(label="Файл", menu=file_menu)

    process_menu = tk.Menu(menubar, tearoff=0, **style)
    process_menu.add_command(label="Запустить (активная вкладка)",
                             accelerator=accel("<Control-Return>"),
                             command=actions.get("run"))
    process_menu.add_command(label="Сохранить с настройками",
                             accelerator=accel("<Control-s>"),
                             command=actions.get("save"))
    process_menu.add_separator()
    process_menu.add_command(label="Сбросить вкладку",
                             accelerator=accel("<Control-z>"),
                             command=actions.get("reset"))
    menubar.add_cascade(label="Обработка", menu=process_menu)

    service_menu = tk.Menu(menubar, tearoff=0, **style)
    service_menu.add_command(label="Проверка системы",
                             accelerator=accel("<F5>"),
                             command=actions.get("system_check"))
    service_menu.add_command(label="Открыть папку с настройками",
                             command=actions.get("open_config"))
    service_menu.add_command(label="Открыть папку с логами",
                             command=actions.get("open_logs"))
    service_menu.add_separator()
    service_menu.add_command(label="Карта уверенности (что доказано шумом)",
                             command=actions.get("confidence_map"))
    service_menu.add_command(label="Измерить комнату и убрать эхо…",
                             command=actions.get("room"))
    service_menu.add_command(label="Шум: проверка двумя способами",
                             command=actions.get("noise_check"))
    menubar.add_cascade(label="Сервис", menu=service_menu)

    help_menu = tk.Menu(menubar, tearoff=0, **style)
    help_menu.add_command(label="Горячие клавиши",
                          accelerator=accel("<F1>"),
                          command=actions.get("shortcuts"))
    help_menu.add_command(label="О программе", command=actions.get("about"))
    menubar.add_cascade(label="Справка", menu=help_menu)

    try:
        root.config(menu=menubar)
    except tk.TclError:
        # A stubbed Tk in tests has no menu support; the menu is cosmetic, so
        # returning it without attaching keeps the rest of startup working.
        pass
    return menubar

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


class CustomMenuBar:
    """A themed menu bar made of ttk widgets.

    ``menus`` is a list of ``(label, entries)``; an entry is one of
    ``("command", text, callable, enabled)``, ``("separator",)`` or
    ``("cascade", text, [entries...])``.
    """

    def __init__(self, root, theme):
        self.root = root
        self.theme = theme
        self.frame = ttk.Frame(root, style="MenuBar.TFrame")
        self._menus = []            # [(label, entries, button), ...]
        self._popup = None          # the open Toplevel, if any
        self._open_index = None
        self._click_binding = None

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
        return self.frame

    def refresh(self, menus):
        """Replace the contents and repaint, e.g. after the recent list changed."""
        for child in list(self.frame.winfo_children()):
            child.destroy()
        self.close()
        self._menus = [[label, entries, None] for label, entries in menus]
        self.build()
        return self.frame

    # -- interaction ------------------------------------------------------
    def _hover(self, index):
        if self._open_index is not None and self._open_index != index:
            self._open(index)

    def _toggle(self, index):
        if self._open_index == index:
            self.close()
        else:
            self._open(index)

    def close(self):
        if self._popup is not None:
            try:
                self._popup.destroy()
            except Exception:
                pass
            self._popup = None
        self._open_index = None
        if self._click_binding is not None:
            try:
                self.root.unbind("<Button-1>", self._click_binding)
            except Exception:
                pass
            self._click_binding = None

    def _open(self, index):
        self.close()
        if not (0 <= index < len(self._menus)):
            return
        label, entries, button = self._menus[index]
        self._open_index = index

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
        self._fill(body, entries)

        # Close on a click anywhere else. Binding on the root only would miss
        # clicks on child widgets, so the binding is installed while the popup
        # is open and removed by close().
        self._click_binding = self.root.bind("<Button-1>", self._on_root_click,
                                             add="+")
        popup.bind("<Escape>", lambda _e: self.close())

        try:
            popup.update_idletasks()
            x = button.winfo_rootx()
            y = button.winfo_rooty() + button.winfo_height() + 2
            popup.geometry(f"+{x}+{y}")
        except Exception:
            pass

    def _fill(self, parent, entries):
        for entry in entries:
            kind = entry[0]
            if kind == "separator":
                ttk.Frame(parent, style="MenuSep.TFrame", height=1).pack(
                    fill=tk.X, pady=4)
                continue
            if kind == "cascade":
                _, text, sub_entries = entry
                holder = ttk.Frame(parent, style="Menu.TFrame")
                holder.pack(fill=tk.X)
                ttk.Label(holder, text=f"{text}  ▸", style="MenuItem.TLabel"
                          ).pack(fill=tk.X, padx=10, pady=4)
                self._fill(holder, sub_entries)
                continue
            _, text, command, enabled = entry
            item = ttk.Button(parent, text=text, style="MenuItem.TButton",
                              takefocus=False,
                              state=(tk.NORMAL if enabled else tk.DISABLED))
            item.pack(fill=tk.X)
            if enabled and command is not None:
                item.configure(command=lambda fn=command: self._run(fn))

    def _run(self, fn):
        self.close()
        try:
            fn()
        except Exception:
            pass

    def _on_root_click(self, event):
        if self._popup is None:
            return
        widget = getattr(event, "widget", None)
        try:
            if widget is not None and str(widget).startswith(str(self._popup)):
                return
        except Exception:
            pass
        self.close()


def menu_entries(actions, recent_files=None, on_open_recent=None):
    """The menu contents as data, so both builders draw the same thing."""

    def accel(combo):
        return f"   {format_shortcut(combo)}" if combo in SHORTCUTS else ""

    file_entries = [
        ("command", "Открыть файл…" + accel("<Control-o>"),
         actions.get("open"), True),
    ]
    recent = [path for path in (recent_files or []) if path]
    if recent:
        sub = [("command", os.path.basename(path), 
                (lambda item=path: on_open_recent(item))
                if on_open_recent else None, True)
               for path in recent]
        sub.append(("separator",))
        sub.append(("command", "Очистить список",
                    actions.get("clear_recent"), True))
    else:
        sub = [("command", "Пусто", None, False)]
    file_entries.append(("cascade", "Недавние", sub))
    file_entries.append(("separator",))
    file_entries.append(("command", "Выход" + accel("<Control-q>"),
                         actions.get("quit"), True))

    process_entries = [
        ("command", "Запустить (активная вкладка)" + accel("<Control-Return>"),
         actions.get("run"), True),
        ("command", "Сохранить с настройками" + accel("<Control-s>"),
         actions.get("save"), True),
        ("separator",),
        ("command", "Сбросить вкладку" + accel("<Control-z>"),
         actions.get("reset"), True),
    ]

    service_entries = [
        ("command", "Проверка системы" + accel("<F5>"),
         actions.get("system_check"), True),
        ("command", "Открыть папку с настройками",
         actions.get("open_config"), True),
        ("command", "Открыть папку с логами",
         actions.get("open_logs"), True),
        ("separator",),
        ("command", "Карта уверенности (что доказано шумом)",
         actions.get("confidence_map"), True),
        ("command", "Измерить комнату и убрать эхо…",
         actions.get("room"), True),
        ("command", "Шум: проверка двумя способами",
         actions.get("noise_check"), True),
    ]

    help_entries = [
        ("command", "Горячие клавиши" + accel("<F1>"),
         actions.get("shortcuts"), True),
        ("command", "О программе", actions.get("about"), True),
    ]

    return [
        ("Файл", file_entries),
        ("Обработка", process_entries),
        ("Сервис", service_entries),
        ("Справка", help_entries),
    ]


def build_menubar_custom(root, actions, recent_files=None,
                         on_open_recent=None, theme=None):
    """Build the themed menu bar and return the frame to place in the window."""
    if theme is None:
        from ui.theme import Theme as theme
    bar = CustomMenuBar(root, theme)
    for label, entries in menu_entries(actions, recent_files, on_open_recent):
        bar.add_menu(label, entries)
    bar.build()
    return bar
