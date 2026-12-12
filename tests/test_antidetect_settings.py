"""Tests for the pure post-processing settings collector.

The collector used to live inside the GUI handler, where a wrong key could only
be noticed by running the window and listening to the result. Pulling it out
made one real defect visible immediately: the panel names room tone ``ad_room``
and stereo width ``ad_stereo``, while the processor expects ``room_tone`` and
``stereo_humanize``. Deriving the key from the widget name by dropping the
``ad_`` prefix turned both effects into ``False`` - they would have been
silently skipped while the checkboxes stayed ticked.

The tests below pin the mapping, the completeness of the dict, and the clamps.
"""

import unittest

from core.antidetect_settings import (PITCH_CENTS_RANGE, ROOM_LEVEL_RANGE,
                                      TEMPO_FACTOR_RANGE, WARMTH_RANGE,
                                      collect_postprocess_settings)

# The values a freshly opened panel holds (see app.settings.DEFAULTS).
PANEL = {
    "ad_resample": True,
    "ad_micro_pitch": True,
    "ad_pitch_cents": 5.0,
    "ad_micro_tempo": False,
    "ad_tempo_factor": 0.998,
    "ad_analog": True,
    "ad_warmth": 0.3,
    "ad_room": True,
    "ad_room_level": -55.0,
    "ad_stereo": True,
    "ad_vinyl": False,
    "ad_dither": True,
}

EXPECTED_KEYS = {
    "resample", "micro_pitch", "pitch_cents", "micro_tempo", "tempo_factor",
    "analog", "warmth", "room_tone", "room_level", "stereo_humanize",
    "vinyl", "dither", "analog_noise",
}


class MappingTest(unittest.TestCase):
    def test_every_processor_key_is_present(self):
        """A missing key would silently fall back to the processor's default."""
        settings = collect_postprocess_settings(PANEL.get)
        self.assertEqual(set(settings), EXPECTED_KEYS)

    def test_widget_names_map_to_the_right_keys(self):
        """ad_room -> room_tone and ad_stereo -> stereo_humanize.

        Dropping the "ad_" prefix produced keys the processor ignores, so both
        effects were skipped while their checkboxes stayed ticked.
        """
        settings = collect_postprocess_settings(PANEL.get)
        self.assertTrue(settings["room_tone"])
        self.assertTrue(settings["stereo_humanize"])
        self.assertNotIn("ad_room", settings)
        self.assertNotIn("stereo", settings)

    def test_checkboxes_are_read_as_booleans(self):
        settings = collect_postprocess_settings(PANEL.get)
        for key in ("resample", "micro_pitch", "micro_tempo", "analog",
                    "room_tone", "stereo_humanize", "vinyl", "dither"):
            self.assertIsInstance(settings[key], bool, key)

    def test_unchecked_effects_stay_off(self):
        values = dict(PANEL, ad_vinyl=True, ad_micro_tempo=True,
                      ad_room=False, ad_stereo=False)
        settings = collect_postprocess_settings(values.get)
        self.assertTrue(settings["vinyl"])
        self.assertTrue(settings["micro_tempo"])
        self.assertFalse(settings["room_tone"])
        self.assertFalse(settings["stereo_humanize"])


class ClampTest(unittest.TestCase):
    def test_values_inside_the_range_pass_through(self):
        settings = collect_postprocess_settings(PANEL.get)
        self.assertAlmostEqual(settings["pitch_cents"], 5.0)
        self.assertAlmostEqual(settings["tempo_factor"], 0.998)
        self.assertAlmostEqual(settings["warmth"], 0.3)
        self.assertAlmostEqual(settings["room_level"], -55.0)

    def test_values_outside_the_range_are_clamped(self):
        """A restored settings file can hold anything; the processor cannot."""
        crazy = dict(PANEL, ad_pitch_cents=500.0, ad_tempo_factor=0.5,
                     ad_warmth=9.0, ad_room_level=0.0)
        settings = collect_postprocess_settings(crazy.get)
        self.assertEqual(settings["pitch_cents"], PITCH_CENTS_RANGE[1])
        self.assertEqual(settings["tempo_factor"], TEMPO_FACTOR_RANGE[0])
        self.assertEqual(settings["warmth"], WARMTH_RANGE[1])
        self.assertEqual(settings["room_level"], ROOM_LEVEL_RANGE[1])

    def test_negative_pitch_is_clamped_to_zero(self):
        """Cents are always a magnitude; the sign is chosen inside the processor."""
        settings = collect_postprocess_settings(dict(PANEL, ad_pitch_cents=-12.0).get)
        self.assertEqual(settings["pitch_cents"], 0.0)

    def test_room_tone_can_never_become_audible(self):
        settings = collect_postprocess_settings(dict(PANEL, ad_room_level=-5.0).get)
        self.assertLessEqual(settings["room_level"], ROOM_LEVEL_RANGE[1])


class FixedValueTest(unittest.TestCase):
    def test_analog_noise_is_fixed(self):
        """Not exposed in the panel, so the collector must supply it."""
        settings = collect_postprocess_settings(PANEL.get)
        self.assertEqual(settings["analog_noise"], -60.0)

    def test_string_numbers_from_a_settings_file_are_converted(self):
        """JSON round-trips can hand back strings; float() must not explode."""
        values = dict(PANEL, ad_pitch_cents="4.5", ad_warmth="0.2")
        settings = collect_postprocess_settings(values.get)
        self.assertAlmostEqual(settings["pitch_cents"], 4.5)
        self.assertAlmostEqual(settings["warmth"], 0.2)


if __name__ == "__main__":
    unittest.main()
