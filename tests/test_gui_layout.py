"""Guard against mixed geometry managers inside one container.

Tk refuses to manage one frame's children with both ``pack`` and ``grid``.
This is not a theoretical concern: adding a preset block that always called
``pack`` inside the enhancement tab -- whose children are laid out with
``grid`` -- made ``AudioEnhancerGUI.__init__`` raise

    TclError: cannot use geometry manager pack inside ...
    which already has slaves managed by grid

so the whole window failed to open. A stubbed Tk does not notice, because the
stub provides no geometry manager at all; only a real Tk catches it. This test
therefore runs solely where Tk and a display exist and simply opening the
window is enough to cover it.
"""

import unittest

try:
    import tkinter as tk
except Exception:  # pragma: no cover - depends on the interpreter build
    tk = None


@unittest.skipIf(tk is None, "tkinter is unavailable in this environment")
class GeometryManagerTest(unittest.TestCase):
    def test_window_builds_without_mixing_pack_and_grid(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:  # pragma: no cover - headless
            self.skipTest(f"Tk display is unavailable: {exc}")

        root.withdraw()
        app = None
        try:
            from ui.gui import AudioEnhancerGUI

            # Building the widgets is the assertion: a geometry conflict raises
            # TclError here, pointing at the offending tab.
            app = AudioEnhancerGUI(root)
            root.update_idletasks()
            # Four top-level groups now, each holding its own pages. The count
            # is derived from the class rather than hard-coded so that adding a
            # page does not silently stop testing the rest.
            self.assertEqual(len(app.notebook.tabs()), len(AudioEnhancerGUI.GROUPS))
            for index in range(len(app.notebook.tabs())):
                with self.subTest(tab=index):
                    app.notebook.select(index)
                    root.update_idletasks()
            # Every group's own notebook has to open too: a geometry conflict
            # inside a page only surfaces when that page is mapped.
            for key, sub in app._subbooks.items():
                if sub is None:
                    continue
                for index in range(len(sub.tabs())):
                    with self.subTest(subbook=key, tab=index):
                        sub.select(index)
                        root.update_idletasks()
        finally:
            try:
                if app is not None:
                    app._on_close()
                else:
                    root.destroy()
            except tk.TclError:
                pass


if __name__ == "__main__":
    unittest.main()
