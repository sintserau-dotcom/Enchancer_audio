import os
import tempfile
import threading
import unittest

try:
    import tkinter as tk
except ImportError:
    tk = None


@unittest.skipIf(tk is None, "tkinter is unavailable in this environment")
class GuiSmokeTests(unittest.TestCase):
    def setUp(self):
        # The window saves its state on close. Point that at a temporary file so
        # a test run never writes into the real user profile (the CI machine has
        # a read-only or redirected APPDATA, and a developer machine keeps their
        # own settings intact).
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._previous_config = os.environ.get("ENHANCER_AUDIO_CONFIG")
        os.environ["ENHANCER_AUDIO_CONFIG"] = os.path.join(
            self._tmp.name, "settings.json")
        self.addCleanup(self._restore_config)

    def _restore_config(self):
        if self._previous_config is None:
            os.environ.pop("ENHANCER_AUDIO_CONFIG", None)
        else:
            os.environ["ENHANCER_AUDIO_CONFIG"] = self._previous_config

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
            self.assertEqual(len(app.notebook.tabs()),
                             len(AudioEnhancerGUI.GROUPS))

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
            # Closing must never mask the real result of the test: on Windows a
            # window can already be gone when the menu "Выход" and the window
            # button both fire, and the teardown would then raise over a passing
            # assertion.
            try:
                if app is not None:
                    app._on_close()
                else:
                    root.destroy()
            except tk.TclError:
                pass


if __name__ == "__main__":
    unittest.main()
