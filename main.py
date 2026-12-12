import sys
import tkinter as tk
from pathlib import Path

from app.dpi import configure_tk_scaling, enable_high_dpi
from shared.logging_utils import setup_logging
from ui.gui import AudioEnhancerGUI

if __name__ == "__main__":
    # DPI awareness has to be declared before the first window exists, otherwise
    # Windows bitmap-scales the whole UI and every font looks blurry.
    enable_high_dpi()
    setup_logging(Path(__file__).resolve().parent)
    root = tk.Tk()
    configure_tk_scaling(root)
    app = AudioEnhancerGUI(root)
    try:
        root.mainloop()
    except KeyboardInterrupt:
        # Ctrl+C in a console should close the player and save settings rather
        # than dumping a traceback over the user's work.
        app._on_close()
        sys.exit(0)
