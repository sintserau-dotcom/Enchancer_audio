"""Make Tk render sharply on high-DPI displays.

Without an explicit DPI declaration Windows either blurs the window (bitmap
scaling) or leaves it tiny on a 150 % display, because Tk picks up the system DPI
only after the first window exists. Calling :func:`enable_high_dpi` before
``tk.Tk()`` fixes both, and it is a no-op everywhere else.
"""

from __future__ import annotations

import sys

__all__ = ["enable_high_dpi", "configure_tk_scaling"]

# Windows DPI awareness contexts. 2 = per-monitor DPI aware, which is what a
# normal desktop app wants: the window can move between screens with different
# scaling and stays sharp.
_PER_MONITOR_AWARE = 2


def enable_high_dpi() -> bool:
    """Declare DPI awareness to Windows. Returns True when it was applied.

    Must run before the first ``tk.Tk()``. All failures are swallowed: an older
    Windows or a locked-down shell should still get a working window, just a
    blurrier one.
    """
    if sys.platform != "win32":
        return False
    try:
        import ctypes
    except Exception:
        return False
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(_PER_MONITOR_AWARE)
        return True
    except Exception:
        pass
    try:
        # Windows 7 fallback.
        ctypes.windll.user32.SetProcessDPIAware()
        return True
    except Exception:
        return False


def configure_tk_scaling(root) -> float:
    """Align Tk's point-to-pixel ratio with the screen's real DPI.

    Returns the scale factor that was applied (``1.0`` on a standard display).
    Tk assumes 72 dpi, so on a 144 dpi screen every font and pad would be half
    the intended size without this correction.
    """
    try:
        dpi = float(root.winfo_fpixels("1i"))
    except Exception:
        return 1.0
    if dpi <= 0:
        return 1.0
    scale = dpi / 72.0
    # Clamp: a wildly wrong DPI report must not produce unreadable 4x fonts.
    scale = min(3.0, max(1.0, scale))
    try:
        root.tk.call("tk", "scaling", scale)
    except Exception:
        return 1.0
    return scale
