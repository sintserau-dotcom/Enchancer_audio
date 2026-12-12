"""Turn the post-processing widgets into the settings dict the processor takes.

This lived inside the GUI handler, where it could only be exercised by
building a window. It is a pure function of thirteen values, so it belongs
here, where it can be tested and read without a display.

Two behaviours are easy to get wrong and are therefore explicit:

* **Every key is always present.** ``AntiDetectProcessor.process`` reads
  ``settings.get('x', default)`` throughout; a missing key silently falls back
  to the processor's own default, which may differ from what the panel shows.
  Returning the full dict means what the user sees is what runs.
* **Values are clamped here, not trusted from the widgets.** A range slider
  normally cannot leave its range, but a restored session, a hand-edited
  settings file, or a future UI change can. Clamping at this boundary keeps
  the processor's assumptions true regardless of who filled the dict.
"""

from typing import Callable

__all__ = [
    "collect_postprocess_settings",
    "PITCH_CENTS_RANGE",
    "TEMPO_FACTOR_RANGE",
    "WARMTH_RANGE",
    "ROOM_LEVEL_RANGE",
]

# Limits mirror what the processor is willing to do: tiny deliberate changes,
# never a re-performance. Kept next to the collector so the UI, the settings
# file and the processor cannot drift apart.
PITCH_CENTS_RANGE = (0.0, 8.0)
TEMPO_FACTOR_RANGE = (0.997, 1.003)
WARMTH_RANGE = (0.0, 0.4)
# Room tone is meant to sit under the material, so it is capped well below
# audibility as a separate layer.
ROOM_LEVEL_RANGE = (-80.0, -50.0)

# Fixed by the design rather than exposed: vinyl is a deliberate colour, and
# the analog hiss is part of the saturation stage, not a separate control.
ANALOG_NOISE_DB = -60.0

# Widget name -> settings key. These are not always the same word: the panel
# calls room tone "ad_room" and stereo width "ad_stereo", while the processor
# expects "room_tone" and "stereo_humanize". Deriving one from the other by
# string surgery silently disabled both effects, so the mapping is written out.
_BOOLEAN_WIDGETS = {
    "ad_resample": "resample",
    "ad_micro_pitch": "micro_pitch",
    "ad_micro_tempo": "micro_tempo",
    "ad_analog": "analog",
    "ad_room": "room_tone",
    "ad_stereo": "stereo_humanize",
    "ad_vinyl": "vinyl",
    "ad_dither": "dither",
}


def _clamp(value, low, high):
    return max(low, min(float(value), high))


def collect_postprocess_settings(get: Callable[[str], object]) -> dict:
    """Build the processor settings from a ``name -> value`` getter.

    ``get`` receives a widget attribute name (``ad_resample`` and so on) and
    returns its current value. Passing a getter keeps this module free of any
    knowledge about Tk while the GUI keeps owning the widgets.
    """
    settings = {key: bool(get(widget))
                for widget, key in _BOOLEAN_WIDGETS.items()}
    settings["pitch_cents"] = _clamp(get("ad_pitch_cents"), *PITCH_CENTS_RANGE)
    settings["tempo_factor"] = _clamp(get("ad_tempo_factor"), *TEMPO_FACTOR_RANGE)
    settings["warmth"] = _clamp(get("ad_warmth"), *WARMTH_RANGE)
    settings["room_level"] = _clamp(get("ad_room_level"), *ROOM_LEVEL_RANGE)
    settings["analog_noise"] = ANALOG_NOISE_DB
    return settings
