import threading
import unittest

try:
    import tkinter as tk
except ImportError:
    tk = None


@unittest.skipIf(tk is None, "tkinter is unavailable in this environment")
class GuiSmokeTests(unittest.TestCase):
    def test_main_window_builds_all_tabs_and_closes(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk display is unavailable: {exc}")

        root.withdraw()
        app = None
        try:
            from ui.gui import AudioEnhancerGUI

            app = AudioEnhancerGUI(root)
            root.update_idletasks()
            self.assertEqual(len(app.notebook.tabs()), 9)

            received = []
            worker = threading.Thread(
                target=lambda: app._ui(received.append, "queued update")
            )
            worker.start()
            worker.join(timeout=2)
            self.assertFalse(worker.is_alive())
            app._process_ui_queue()
            self.assertEqual(received, ["queued update"])
        finally:
            if app is not None:
                app._on_close()
            else:
                root.destroy()


if __name__ == "__main__":
    unittest.main()
