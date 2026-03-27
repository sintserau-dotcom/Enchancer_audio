import tkinter as tk
from pathlib import Path

from shared.logging_utils import setup_logging
from ui.gui import AudioEnhancerGUI

if __name__ == "__main__":
    setup_logging(Path(__file__).resolve().parent)
    root = tk.Tk()
    app = AudioEnhancerGUI(root)
    root.mainloop()
