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
except Exception:  # pragma: no cover - depends on the interpreter build
    tk = None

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

    Tk's classic menu is not a ttk widget, so ``ttk.Style`` never touches it:
    on Windows it stayed white, a 23-pixel pure-white strip across the top of
    an otherwise dark window. Every option below is declared by tkMenu.c
    (-background, -foreground, -activebackground, -activeforeground,
    -activeborderwidth, -borderwidth, -font), so none of them can raise
    TclError; ``-selectcolor`` is deliberately absent because it only applies
    to check/radio entries.

    ``tk.Menu`` also merges this through a dict for both the bar and every
    dropdown, so the whole menu keeps one look.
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
