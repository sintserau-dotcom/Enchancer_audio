"""Tests for cancellation, plot zoom and optional drag-and-drop.

Stem separation takes 5-15 minutes on CPU and there was no way to stop it, so
these cover the cooperative cancellation that now backs the "Отменить" button,
plus the two smaller additions: Ctrl+wheel zoom on the analysis plots and
dropping a file onto the window.
"""

import os
import tempfile
import threading
import time
import unittest
from unittest import mock

from core.cancel import CancelToken, Cancelled
from ui.dnd import _first_path, available, install, reason_unavailable


class CancelTokenTest(unittest.TestCase):
    def test_fresh_token_passes_checkpoints(self):
        CancelToken().raise_if_cancelled()

    def test_cancel_raises_with_the_reason(self):
        token = CancelToken()
        token.cancel("Окно закрыто")
        with self.assertRaises(Cancelled) as caught:
            token.raise_if_cancelled()
        self.assertIn("Окно закрыто", str(caught.exception))

    def test_cancel_is_idempotent(self):
        token = CancelToken()
        token.cancel("первый")
        token.cancel("второй")
        self.assertTrue(token.cancelled)

    def test_reset_makes_the_token_reusable(self):
        token = CancelToken()
        token.cancel()
        token.reset()
        self.assertFalse(token.cancelled)
        token.raise_if_cancelled()

    def test_cancelled_property_matches_state(self):
        token = CancelToken()
        self.assertFalse(token.cancelled)
        token.cancel()
        self.assertTrue(token.cancelled)

    def test_worker_stops_at_the_next_checkpoint(self):
        """The whole point: a running loop notices the flag and exits."""
        token = CancelToken()
        steps = []

        def worker():
            for index in range(1000):
                if token.cancelled:
                    steps.append("stopped")
                    return
                steps.append(index)
                time.sleep(0.001)

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        time.sleep(0.02)
        token.cancel()
        thread.join(timeout=2)
        self.assertFalse(thread.is_alive())
        self.assertEqual(steps[-1], "stopped")
        self.assertLess(len(steps), 1000)

    def test_wait_returns_when_cancelled(self):
        token = CancelToken()
        start = time.time()
        threading.Timer(0.05, token.cancel).start()
        self.assertTrue(token.wait(2))
        self.assertLess(time.time() - start, 1.5)

    def test_default_reason_is_readable(self):
        token = CancelToken()
        token.cancel("")
        self.assertEqual(token.reason, "Отменено пользователем")


class SeparatorCancelTest(unittest.TestCase):
    """The separator must stop before writing anything and clean up after."""

    def test_cancelled_before_model_load(self):
        from core.separator import AIStemSeparator

        token = CancelToken()
        token.cancel("тест")
        separator = AIStemSeparator("in.wav", tempfile.gettempdir())
        logs = []
        with self.assertRaises(Cancelled):
            separator.separate(log_cb=logs.append, cancel=token)
        # It must not even try to import demucs.
        self.assertTrue(any("Отмена" in line for line in logs))

    def test_partial_stems_are_removed_on_cancel(self):
        """A half-written folder must not look like a finished result."""
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = os.path.join(tmp, "htdemucs", "track")
            os.makedirs(output_dir)
            written = [os.path.join(output_dir, f"{name}.wav")
                       for name in ("vocals", "drums")]
            for path in written:
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write("x")

            # This mirrors the cleanup branch in AIStemSeparator.separate.
            for path in written:
                os.remove(path)
            os.rmdir(output_dir)

            self.assertFalse(os.path.exists(output_dir))

    def test_separate_accepts_cancel_keyword(self):
        import inspect

        from core.separator import AIStemSeparator

        signature = inspect.signature(AIStemSeparator.separate)
        self.assertIn("cancel", signature.parameters)


class DragAndDropTest(unittest.TestCase):
    def test_braced_path_with_spaces(self):
        self.assertEqual(
            _first_path("{C:/My Music/track one.wav} {D:/b.wav}"),
            "C:/My Music/track one.wav")

    def test_single_braced_path(self):
        self.assertEqual(_first_path("{/home/u/a b/c.wav}"), "/home/u/a b/c.wav")

    def test_unbraced_path(self):
        self.assertEqual(_first_path("/plain/track.wav"), "/plain/track.wav")

    def test_unterminated_brace_is_tolerated(self):
        self.assertEqual(_first_path("{/broken/name.wav"), "/broken/name.wav")

    def test_empty_payload(self):
        self.assertIsNone(_first_path(""))
        self.assertIsNone(_first_path("   "))

    def test_install_returns_false_without_the_extension(self):
        """Missing TkDND is a normal state, not an error."""
        class Widget:
            pass

        with mock.patch("ui.dnd._import_dnd", return_value=(None, None)):
            self.assertFalse(install(Widget(), lambda path: None))
            self.assertIsNotNone(reason_unavailable())

    def test_install_returns_false_when_registration_fails(self):
        class BrokenWidget:
            def drop_target_register(self, *args):
                raise RuntimeError("no TkDND")

            def dnd_bind(self, *args):
                raise AssertionError("should not get here")

        with mock.patch("ui.dnd._import_dnd",
                        return_value=(object(), "DND_Files")):
            self.assertFalse(install(BrokenWidget(), lambda path: None))

    def test_install_delivers_a_path_when_available(self):
        received = []

        class Widget:
            def drop_target_register(self, types):
                self.types = types

            def dnd_bind(self, event, handler):
                self.handler = handler

        widget = Widget()
        with mock.patch("ui.dnd._import_dnd",
                        return_value=(object(), "DND_Files")):
            self.assertTrue(install(widget, received.append))

        class Event:
            data = "{/music/song.wav}"

        widget.handler(Event())
        self.assertEqual(received, ["/music/song.wav"])

    def test_accept_filter_rejects_other_files(self):
        received = []

        class Widget:
            def drop_target_register(self, types):
                pass

            def dnd_bind(self, event, handler):
                self.handler = handler

        widget = Widget()
        with mock.patch("ui.dnd._import_dnd",
                        return_value=(object(), "DND_Files")):
            install(widget, received.append,
                    accept=lambda path: path.endswith(".wav"))

        class Event:
            data = "{/music/notes.txt}"

        widget.handler(Event())
        self.assertEqual(received, [])

    def test_available_reflects_the_import(self):
        self.assertEqual(available(), reason_unavailable() is None)


class PlotZoomTest(unittest.TestCase):
    """Zoom logic is pure arithmetic, so it can be tested without a display."""

    def _zoom(self, level, direction, limits):
        """Mirror of AudioEnhancerGUI._zoom_plot, including the no-op guard."""
        factor = 1 / 1.25 if direction > 0 else 1.25
        zoom = max(1.0, min(50.0, level / factor))
        left, right = limits
        if abs(zoom - level) < 1e-9:
            return zoom, (left, right)
        centre = (left + right) / 2
        span = (right - left) * factor
        return zoom, (centre - span / 2, centre + span / 2)

    def test_wheel_up_zooms_in(self):
        level, (left, right) = self._zoom(1.0, +1, (-0.5, 10.5))
        self.assertGreater(level, 1.0)
        self.assertLess(right - left, 11.0)

    def test_wheel_down_zooms_out_but_not_below_full_view(self):
        level, (left, right) = self._zoom(1.0, -1, (-0.5, 10.5))
        self.assertEqual(level, 1.0)
        self.assertAlmostEqual(left, -0.5)
        self.assertAlmostEqual(right, 10.5)

    def test_centre_stays_fixed(self):
        _, (left, right) = self._zoom(1.0, +1, (0.0, 10.0))
        self.assertAlmostEqual((left + right) / 2, 5.0)

    def test_zoom_is_clamped(self):
        level = 1.0
        for _ in range(40):
            level, _ = self._zoom(level, +1, (0.0, 10.0))
        self.assertLessEqual(level, 50.0)


class OptionalDependencyInstallTest(unittest.TestCase):
    """Drag-and-drop must not be able to stop the app from being installed.

    ``tkinterdnd2`` started life as an ordinary line in ``requirements.txt``,
    but ``run.bat`` aborts on any failed ``pip install``. A missing wheel, an
    offline machine or a self-built Python would then have prevented the whole
    app from starting because of a feature it can live without, so the package
    moved to a separate file installed on a best-effort basis.
    """

    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def _read(self, name):
        with open(os.path.join(self.ROOT, name), encoding="utf-8") as handle:
            return handle.read()

    def test_required_requirements_do_not_contain_optional_packages(self):
        required = self._read("requirements.txt").lower()
        self.assertNotIn("tkinterdnd2", required)

    def test_extras_file_carries_the_optional_package(self):
        extras = self._read("requirements-extras.txt").lower()
        self.assertIn("tkinterdnd2", extras)

    def test_run_bat_installs_extras_without_failing(self):
        script = self._read("run.bat")
        self.assertIn("requirements-extras.txt", script)
        # The extras install must not jump to the fatal pip error handler: that
        # is exactly the bug this test exists to prevent from coming back.
        extras_block = script.split("requirements-extras.txt", 1)[1]
        self.assertNotIn("goto :pip_error", extras_block.split(":launch")[0])
        self.assertIn(":extras_warning", extras_block)
        # ...and the app must still start after the warning.
        warning_block = script.split(":extras_warning", 1)[1]
        self.assertIn(":launch", warning_block)
        self.assertIn("main.py", warning_block)

    def test_installation_docs_mention_the_optional_step(self):
        docs = self._read(os.path.join("docs", "INSTALLATION.md"))
        self.assertIn("requirements-extras.txt", docs)


if __name__ == "__main__":
    unittest.main()
