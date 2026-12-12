"""Optional drag-and-drop of audio files onto the window.

Dragging a file onto the window is the fastest way to start working, and every
desktop app does it. Tk cannot do it by itself: it needs ``tkinterdnd2``, which
bundles the TkDND extension.

Making that a hard dependency would break ``run.bat`` on machines where the
extension fails to load, so it is optional: when the package is missing or the
extension refuses to initialise, :func:`install` reports why and returns False,
and the rest of the app behaves exactly as before. Everything else keeps working;
only the drop target is absent.
"""

from __future__ import annotations

from typing import Callable, Optional

__all__ = ["available", "install", "reason_unavailable", "AUDIO_DROP_TYPES"]

# TkDND matches on the platform's URI list, which is what Explorer, Nautilus and
# Finder put in the selection when a file is dragged.
AUDIO_DROP_TYPES = ("DND_Files",)


def _import_dnd():
    try:
        from tkinterdnd2 import DND_FILES, TkinterDnD  # noqa: F401
        return TkinterDnD, DND_FILES
    except Exception:
        return None, None


def available() -> bool:
    """True when the TkDND extension can be imported."""
    module, _ = _import_dnd()
    return module is not None


def reason_unavailable() -> Optional[str]:
    """Return a human-readable reason, or None when drag-and-drop works."""
    module, _ = _import_dnd()
    if module is not None:
        return None
    return (
        "Перетаскивание файлов недоступно: не установлен пакет tkinterdnd2. "
        "Установите его командой pip install tkinterdnd2 или открывайте файл "
        "через «Файл → Открыть»."
    )


def _first_path(data: str) -> Optional[str]:
    """Extract one filesystem path from a TkDND payload.

    The payload is a Tcl list; paths with spaces arrive wrapped in braces, e.g.
    ``{C:\\My Music\\track one.wav} {D:\\b.wav}``. Naive ``split()`` breaks such
    paths in half, which is why this walks the string instead.
    """
    if not data:
        return None
    text = data.strip()
    if not text:
        return None
    if text.startswith("{"):
        end = text.find("}")
        return text[1:end] if end > 0 else text[1:]
    # Unbraced: a single token is the whole path; several tokens mean the path
    # really does contain spaces and Tk sent it raw.
    return text


def install(widget, callback: Callable[[str], None],
            accept: Optional[Callable[[str], bool]] = None) -> bool:
    """Register ``widget`` as a drop target for audio files.

    ``callback`` receives the first dropped path that ``accept`` allows. Returns
    False when the extension is unavailable or registration fails; the caller
    can then show :func:`reason_unavailable` once, without treating it as an
    error.
    """
    module, dnd_files = _import_dnd()
    if module is None:
        return False

    def on_drop(event):
        path = _first_path(getattr(event, "data", ""))
        if not path:
            return
        if accept is not None and not accept(path):
            return
        callback(path)

    try:
        widget.drop_target_register(dnd_files)
        widget.dnd_bind("<<Drop>>", on_drop)
    except Exception:
        # A Tk without the TkDND commands raises TclError here.
        return False
    return True
