"""Render the real window and save screenshots of it.

Used so that a reviewer without a display can still look at the GUI: the
window is built by the same code users start (``ui.gui.AudioEnhancerGUI``),
shown for a moment, and captured to PNG.

Only the Windows path does the actual capture, because that is where the CI
runner has a real desktop and a real Tk. On other platforms the script reports
what is missing instead of writing a blank image.

Usage:
    python tools/gui_screenshot.py <output-dir>
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

# Running the file as scripts/.. puts ``tools/`` on sys.path, not the repo
# root, so ``import ui`` would fail. Add the root explicitly.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _pump(root, milliseconds=500):
    """Let Tk process events and paint before the frame is captured."""
    root.after(milliseconds, root.quit)
    root.mainloop()


def _capture_windows(root, out_path):
    """Capture the window including its title bar, via PrintWindow.

    PrintWindow asks the window to draw itself into a bitmap. It works even
    when the window is partly covered, which a plain screen grab does not.
    Returns True on success.
    """
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32

    # winfo_id() is the Tk child window; the decorated frame around it is its
    # root ancestor, and capturing that includes the title bar.
    hwnd = user32.GetAncestor(root.winfo_id(), 2)  # GA_ROOT
    rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return False
    width = rect.right - rect.left
    height = rect.bottom - rect.top
    if width <= 0 or height <= 0:
        return False

    window_dc = user32.GetWindowDC(hwnd)
    memory_dc = gdi32.CreateCompatibleDC(window_dc)
    bitmap = gdi32.CreateCompatibleBitmap(window_dc, width, height)
    gdi32.SelectObject(memory_dc, bitmap)
    # 2 = PW_RENDERFULLCONTENT: needed for windows composed with DWM.
    printed = user32.PrintWindow(hwnd, memory_dc, 2)

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wintypes.DWORD),
            ("biWidth", wintypes.LONG),
            ("biHeight", wintypes.LONG),
            ("biPlanes", wintypes.WORD),
            ("biBitCount", wintypes.WORD),
            ("biCompression", wintypes.DWORD),
            ("biSizeImage", wintypes.DWORD),
            ("biXPelsPerMeter", wintypes.LONG),
            ("biYPelsPerMeter", wintypes.LONG),
            ("biClrUsed", wintypes.DWORD),
            ("biClrImportant", wintypes.DWORD),
        ]

    header = BITMAPINFOHEADER()
    header.biSize = ctypes.sizeof(BITMAPINFOHEADER)
    header.biWidth = width
    header.biHeight = -height  # negative: top-down rows
    header.biPlanes = 1
    header.biBitCount = 32
    header.biCompression = 0  # BI_RGB

    buffer = ctypes.create_string_buffer(width * height * 4)
    lines = gdi32.GetDIBits(memory_dc, bitmap, 0, height, buffer,
                            ctypes.byref(header), 0)
    gdi32.DeleteObject(bitmap)
    gdi32.DeleteDC(memory_dc)
    user32.ReleaseDC(hwnd, window_dc)
    if not printed or lines == 0:
        return False

    from PIL import Image

    image = Image.frombuffer("RGBA", (width, height), buffer,
                             "raw", "BGRA", 0, 1)
    image.convert("RGB").save(out_path)
    return True


def _capture_screen_region(root, out_path):
    """Fallback: grab the screen area the window covers."""
    try:
        from PIL import ImageGrab
    except Exception:
        return False
    try:
        x = root.winfo_rootx()
        y = root.winfo_rooty()
        w = root.winfo_width()
        h = root.winfo_height()
        image = ImageGrab.grab(bbox=(x, y, x + w, y + h))
        image.save(out_path)
        return True
    except Exception:
        return False


def _looks_like_a_window(path):
    """True when the file has real content, not a uniform blank frame."""
    try:
        from PIL import Image
    except Exception:
        return os.path.getsize(path) > 5000
    try:
        with Image.open(path) as image:
            colors = image.convert("RGB").getcolors(maxcolors=200000)
        return colors is not None and len(colors) >= 32
    except Exception:
        return False


def main(argv):
    out_dir = Path(argv[1]) if len(argv) > 1 else Path("docs/screenshots")
    out_dir.mkdir(parents=True, exist_ok=True)

    # A temporary settings file: the run must not read or write the real user
    # profile, and a clean profile gives the default state the user sees first.
    workdir = tempfile.mkdtemp(prefix="enchancer-shot-")
    os.environ["ENHANCER_AUDIO_CONFIG"] = os.path.join(workdir, "settings.json")

    if not sys.platform.startswith("win"):
        print("Скриншот снимается только на Windows-раннере: "
              "здесь нет ни дисплея, ни Tk.", flush=True)
        return 3

    import tkinter as tk

    from ui.gui import AudioEnhancerGUI

    root = tk.Tk()
    app = AudioEnhancerGUI(root)

    # A fixed size so the layout is comparable between runs, clamped to the
    # virtual screen so the window is fully visible for the screen-grab
    # fallback.
    width = min(1440, int(root.winfo_screenwidth()) - 40)
    height = min(900, int(root.winfo_screenheight()) - 60)
    root.geometry(f"{width}x{height}+0+0")
    root.update_idletasks()
    root.update()

    shots = [("restore", "gui-restore.png"), ("enhance", "gui-enhance.png")]
    saved = []
    for page, filename in shots:
        try:
            app._show_page(page)
        except Exception as exc:  # pragma: no cover - reported, not hidden
            print(f"Не удалось открыть страницу {page}: {exc}", flush=True)
            continue
        _pump(root, 600)
        target = out_dir / filename
        ok = _capture_windows(root, target)
        if not ok or not _looks_like_a_window(target):
            ok = _capture_screen_region(root, target) and \
                _looks_like_a_window(target)
        print(f"{filename}: {'снят' if ok else 'НЕ СНЯТ'}", flush=True)
        if ok:
            saved.append(target)

    try:
        app._on_close()
    except Exception:
        pass
    try:
        root.destroy()
    except Exception:
        pass

    if not saved:
        print("Скриншоты не получены: похоже, у раннера нет интерактивного "
              "рабочего стола.", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
