"""Tests for persistent settings, presets, shortcuts and DPI helpers.

These cover the features that make the app pleasant to use daily: the window
remembers what you tuned, presets do the thinking for common jobs, and the menu
and shortcuts are discoverable.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path

from app.dpi import configure_tk_scaling, enable_high_dpi
from app.presets import (ENHANCE_PRESETS, RESTORE_PRESETS, get_preset,
                         preset_names)
from app.settings import (DEFAULTS, MAX_RECENT_FILES, SettingsStore,
                          default_settings_path, sanitize)
from ui.menubar import (SHORTCUTS, _is_typing, bind_shortcuts,
                        format_shortcut, shortcut_text)


class SettingsRoundTripTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "settings.json"

    def test_missing_file_returns_defaults(self):
        store = SettingsStore(self.path)
        self.assertEqual(store.load(), DEFAULTS)
        self.assertIsNone(store.error)

    def test_values_survive_a_restart(self):
        store = SettingsStore(self.path)
        store.save({"noise_prop": 0.85, "deesser": True, "eq_bass_gain": 7.5})
        reloaded = SettingsStore(self.path).load()
        self.assertAlmostEqual(reloaded["noise_prop"], 0.85)
        self.assertTrue(reloaded["deesser"])
        self.assertAlmostEqual(reloaded["eq_bass_gain"], 7.5)

    def test_defaults_fill_missing_keys(self):
        store = SettingsStore(self.path)
        store.save({"noise_prop": 0.4})
        reloaded = store.load()
        self.assertAlmostEqual(reloaded["gate_threshold"],
                               DEFAULTS["gate_threshold"])

    def test_corrupt_file_does_not_raise(self):
        self.path.write_text("{not json", encoding="utf-8")
        store = SettingsStore(self.path)
        self.assertEqual(store.load(), DEFAULTS)
        self.assertIn("не прочитаны", store.error)

    def test_save_is_atomic_and_leaves_no_temp_files(self):
        store = SettingsStore(self.path)
        self.assertTrue(store.save({"noise_prop": 0.5}))
        leftovers = [p.name for p in Path(self._tmp.name).iterdir()
                     if p.name.startswith(".settings-")]
        self.assertEqual(leftovers, [])

    def test_save_reports_failure_instead_of_raising(self):
        # A path whose parent is a file cannot be created as a directory.
        blocker = Path(self._tmp.name) / "blocker"
        blocker.write_text("x", encoding="utf-8")
        store = SettingsStore(blocker / "settings.json")
        self.assertFalse(store.save({"noise_prop": 0.5}))
        self.assertIn("не сохранены", store.error)

    def test_written_file_is_valid_json_with_version(self):
        SettingsStore(self.path).save({"noise_prop": 0.5})
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(payload["version"], 1)
        self.assertIn("settings", payload)


class SanitizeTest(unittest.TestCase):
    def test_out_of_range_values_fall_back(self):
        cleaned = sanitize({"noise_prop": 5.0, "gate_threshold": -500})
        self.assertEqual(cleaned["noise_prop"], DEFAULTS["noise_prop"])
        self.assertEqual(cleaned["gate_threshold"], DEFAULTS["gate_threshold"])

    def test_wrong_types_fall_back(self):
        cleaned = sanitize({"deesser": "yes", "noise_prop": "loud",
                            "recent_files": "nope"})
        self.assertEqual(cleaned["deesser"], DEFAULTS["deesser"])
        self.assertEqual(cleaned["noise_prop"], DEFAULTS["noise_prop"])
        self.assertEqual(cleaned["recent_files"], [])

    def test_unknown_keys_are_dropped(self):
        cleaned = sanitize({"noise_prop": 0.5, "evil_key": "boom"})
        self.assertNotIn("evil_key", cleaned)
        self.assertAlmostEqual(cleaned["noise_prop"], 0.5)

    def test_missing_paths_are_cleared(self):
        # Build the path from a real temporary directory that has been removed:
        # on Windows a literal "/definitely/..." resolves to a drive-qualified
        # path, so a hard-coded POSIX string tests nothing there.
        with tempfile.TemporaryDirectory() as tmp:
            missing = str(Path(tmp) / "gone.wav")
        self.assertFalse(Path(missing).exists())
        cleaned = sanitize({"last_input": missing})
        self.assertEqual(cleaned["last_input"], "")

    def test_existing_paths_are_kept(self):
        with tempfile.NamedTemporaryFile(suffix=".wav") as handle:
            cleaned = sanitize({"last_input": handle.name})
            self.assertEqual(cleaned["last_input"], handle.name)

    def test_stem_volumes_are_clamped(self):
        cleaned = sanitize({"stem_volumes": {"bass": 9.0, "drums": -3,
                                             1234: 1.0}})
        self.assertEqual(cleaned["stem_volumes"]["bass"], 2.0)
        self.assertEqual(cleaned["stem_volumes"]["drums"], 0.0)
        self.assertNotIn(1234, cleaned["stem_volumes"])

    def test_recent_list_is_deduplicated_and_capped(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for index in range(MAX_RECENT_FILES + 4):
                item = Path(tmp) / f"{index}.wav"
                item.write_bytes(b"")
                paths.append(str(item))
            cleaned = sanitize({"recent_files": paths + paths[:2]})
        self.assertEqual(len(cleaned["recent_files"]), MAX_RECENT_FILES)
        self.assertEqual(len(set(cleaned["recent_files"])),
                         len(cleaned["recent_files"]))


class RecentFilesTest(unittest.TestCase):
    def test_push_recent_moves_to_front(self):
        store = SettingsStore(Path(tempfile.gettempdir()) / "unused.json")
        state = {"recent_files": ["b", "c"]}
        updated = store.push_recent(state, "a")
        self.assertEqual(updated["recent_files"], ["a", "b", "c"])

    def test_push_recent_does_not_duplicate(self):
        store = SettingsStore(Path(tempfile.gettempdir()) / "unused.json")
        updated = store.push_recent({"recent_files": ["a", "b"]}, "b")
        self.assertEqual(updated["recent_files"], ["b", "a"])

    def test_empty_path_is_ignored(self):
        store = SettingsStore(Path(tempfile.gettempdir()) / "unused.json")
        state = {"recent_files": ["a"]}
        self.assertEqual(store.push_recent(state, "")["recent_files"], ["a"])


class SettingsPathTest(unittest.TestCase):
    def test_environment_override_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "custom" / "s.json"
            previous = os.environ.get("ENHANCER_AUDIO_CONFIG")
            os.environ["ENHANCER_AUDIO_CONFIG"] = str(target)
            try:
                self.assertEqual(default_settings_path(), target)
            finally:
                if previous is None:
                    os.environ.pop("ENHANCER_AUDIO_CONFIG", None)
                else:
                    os.environ["ENHANCER_AUDIO_CONFIG"] = previous

    def test_path_is_per_user_not_next_to_the_program(self):
        path = default_settings_path()
        self.assertTrue(path.is_absolute())
        self.assertIn("settings.json", path.name)


class PresetTest(unittest.TestCase):
    def test_both_tables_are_not_empty(self):
        self.assertGreaterEqual(len(RESTORE_PRESETS), 4)
        self.assertGreaterEqual(len(ENHANCE_PRESETS), 4)

    def test_every_preset_value_is_inside_its_slider_range(self):
        """A preset must never push a widget outside its from_/to limits."""
        for table in (RESTORE_PRESETS, ENHANCE_PRESETS):
            for name, entry in table.items():
                for key, value in entry["settings"].items():
                    with self.subTest(preset=name, key=key):
                        self.assertIn(key, DEFAULTS)
                        cleaned = sanitize({key: value})[key]
                        self.assertEqual(
                            cleaned, value,
                            f"{name}: {key}={value} would be clipped")

    def test_every_preset_has_a_description(self):
        for table in (RESTORE_PRESETS, ENHANCE_PRESETS):
            for name, entry in table.items():
                with self.subTest(preset=name):
                    self.assertTrue(str(entry["description"]).strip())

    def test_get_preset_returns_a_copy(self):
        first = get_preset("restore", "Голос · подкаст")
        first["noise_prop"] = 0.0
        second = get_preset("restore", "Голос · подкаст")
        self.assertNotEqual(second["noise_prop"], 0.0)

    def test_unknown_preset_raises(self):
        with self.assertRaises(KeyError):
            get_preset("restore", "Такого нет")

    def test_unknown_kind_raises(self):
        with self.assertRaises(ValueError):
            preset_names("nonsense")

    def test_names_and_descriptions_line_up(self):
        for kind, table in (("restore", RESTORE_PRESETS),
                            ("enhance", ENHANCE_PRESETS)):
            pairs = preset_names(kind)
            self.assertEqual([name for name, _ in pairs], list(table))

    def test_restoration_presets_are_distinct(self):
        """Two presets that differ in name must differ in values too."""
        restore = [tuple(sorted(entry["settings"].items()))
                   for entry in RESTORE_PRESETS.values()]
        self.assertEqual(len(restore), len(set(restore)),
                         "duplicate restoration presets")


class ShortcutTest(unittest.TestCase):
    def test_format_renders_readable_text(self):
        text = format_shortcut("<Control-o>")
        self.assertIn("O", text)
        self.assertNotIn("<", text)

    def test_shortcut_list_is_complete(self):
        text = shortcut_text()
        for description in SHORTCUTS.values():
            self.assertIn(description, text)

    def test_all_shortcuts_are_described(self):
        for combo, description in SHORTCUTS.items():
            with self.subTest(combo=combo):
                self.assertTrue(description.strip())
                self.assertNotIn("None", format_shortcut(combo))


class ShortcutBindingTest(unittest.TestCase):
    """Ctrl+Z inside an entry must undo text, not reset the tab."""

    class _Root:
        def __init__(self):
            self.bound = {}

        def bind_all(self, combo, handler):
            self.bound[combo] = handler

    class _Event:
        def __init__(self, widget):
            self.widget = widget

    class _Widget:
        def __init__(self, klass):
            self._klass = klass

        def winfo_class(self):
            return self._klass

    def test_ctrl_keys_are_skipped_while_typing(self):
        root = self._Root()
        calls = []
        bind_shortcuts(root, {"<Control-z>": lambda: calls.append("reset")})
        handler = root.bound["<Control-z>"]
        handler(self._Event(self._Widget("Entry")))
        self.assertEqual(calls, [])

    def test_ctrl_keys_work_outside_text_fields(self):
        root = self._Root()
        calls = []
        bind_shortcuts(root, {"<Control-z>": lambda: calls.append("reset")})
        handler = root.bound["<Control-z>"]
        handler(self._Event(self._Widget("TFrame")))
        self.assertEqual(calls, ["reset"])

    def test_function_keys_always_fire(self):
        root = self._Root()
        calls = []
        bind_shortcuts(root, {"<F1>": lambda: calls.append("help")})
        root.bound["<F1>"](self._Event(self._Widget("Entry")))
        self.assertEqual(calls, ["help"])

    def test_typing_detection(self):
        self.assertTrue(_is_typing(self._Widget("Entry")))
        self.assertTrue(_is_typing(self._Widget("Combobox")))
        self.assertFalse(_is_typing(self._Widget("TFrame")))
        self.assertFalse(_is_typing(None))


class DpiTest(unittest.TestCase):
    def test_noop_off_windows(self):
        import sys

        if sys.platform == "win32":
            self.skipTest("Windows relies on the win32 branch")
        self.assertFalse(enable_high_dpi())

    def test_scaling_is_clamped(self):
        class FakeRoot:
            """Mimics the two Tk attributes the scaling helper touches."""

            def __init__(self, dpi):
                self._dpi = dpi
                self.applied = None
                self.tk = self

            def winfo_fpixels(self, _value):
                return self._dpi

            def call(self, *args):
                self.applied = args

        root = FakeRoot(96.0)
        self.assertAlmostEqual(configure_tk_scaling(root), 96.0 / 72.0)
        extreme = FakeRoot(1000.0)
        self.assertLessEqual(configure_tk_scaling(extreme), 3.0)
        broken = FakeRoot(0)
        self.assertEqual(configure_tk_scaling(broken), 1.0)


if __name__ == "__main__":
    unittest.main()
