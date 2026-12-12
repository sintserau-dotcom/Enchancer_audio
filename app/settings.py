"""Persistent application state that survives a restart.

Everything the user tunes in the window -- levels, thresholds, EQ, paths of
recent files -- used to live only in memory: closing the app reset every slider
to its factory value. This module stores the settings in a small JSON file next
to the user's profile and restores them on the next start.

Design notes:

* The file lives in ``%APPDATA%`` on Windows and ``~/.config`` elsewhere, not
  next to the executable: the app may sit in a read-only folder, and settings
  are per-user by nature.
* Only values that are safe to restore are written. Paths to files that no
  longer exist are dropped on load, so a settings file copied from another
  machine cannot point the app at a missing track.
* Corrupt JSON is not fatal: the file is ignored, defaults are used, and the
  reason is reported so the UI can tell the user once instead of crashing.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

__all__ = [
    "DEFAULTS",
    "SETTINGS_VERSION",
    "SettingsStore",
    "default_settings_path",
    "sanitize",
]

SETTINGS_VERSION = 1

# Only these keys are persisted. Anything else in the file is ignored, which
# keeps a hand-edited or stale settings file from injecting values into widgets
# that never expected them.
_PERSISTED: Dict[str, Any] = {
    # Restoration tab
    "noise_reduction": False,
    "noise_prop": 0.6,
    "gate_enabled": False,
    "gate_threshold": -60.0,
    "gate_ratio": 2.0,
    "deesser": False,
    # Enhancement tab
    "eq_bass_gain": 0.0,
    "eq_mid_gain": 0.0,
    "eq_high_gain": 0.0,
    "compressor_threshold": -18.0,
    "compressor_ratio": 3.0,
    "output_gain_db": 0.0,
    "reverb_wet": 0.0,
    "reverb_room_size": 0.3,
    "limiter_threshold": -0.5,
    # Auto-mastering
    "auto_master_target_lufs": -14.0,
    "auto_master_true_peak": -1.0,
    # Stem separation
    "ai_model": "htdemucs",
    "ai_output_folder": "./separated",
    # Mixer
    "stem_volumes": {},
    "mix_output_path": "",
    # Post-processing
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
    # Interface state
    "active_tab": 0,
    "recent_files": [],
    "last_input": "",
    "last_output": "",
}

DEFAULTS: Dict[str, Any] = dict(_PERSISTED)

# Number of recently opened files remembered by the "Файл → Недавние" menu.
MAX_RECENT_FILES = 8

# Ranges guard the widgets against a settings file that was edited by hand or
# written by an older version with different limits. A slider handed a value
# outside its `from_`/`to` still redraws, but the processing code would get an
# impossible number.
_RANGES = {
    "noise_prop": (0.0, 1.0),
    "gate_threshold": (-80.0, -10.0),
    "gate_ratio": (1.0, 20.0),
    "eq_bass_gain": (-12.0, 12.0),
    "eq_mid_gain": (-12.0, 12.0),
    "eq_high_gain": (-12.0, 12.0),
    "compressor_threshold": (-60.0, 0.0),
    "compressor_ratio": (1.0, 20.0),
    "output_gain_db": (-6.0, 6.0),
    "reverb_wet": (0.0, 0.5),
    "reverb_room_size": (0.0, 1.0),
    "limiter_threshold": (-10.0, 0.0),
    "auto_master_target_lufs": (-30.0, -5.0),
    "auto_master_true_peak": (-6.0, -0.1),
    "ad_pitch_cents": (-50.0, 50.0),
    "ad_tempo_factor": (0.9, 1.1),
    "ad_warmth": (0.0, 1.0),
    "ad_room_level": (-80.0, -20.0),
}


def default_settings_path() -> Path:
    """Return the per-user settings file path."""
    override = os.environ.get("ENHANCER_AUDIO_CONFIG")
    if override:
        return Path(override).expanduser()
    if os.name == "nt":
        base = os.environ.get("APPDATA") or os.path.expanduser("~")
        return Path(base) / "AudioRestorerAI" / "settings.json"
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    return Path(base) / "audio-restorer-ai" / "settings.json"


def _coerce(key: str, value: Any) -> Any:
    """Return ``value`` converted to the type of the default, or the default."""
    default = DEFAULTS[key]
    if isinstance(default, bool):
        return value if isinstance(value, bool) else default
    if isinstance(default, (int, float)) and not isinstance(default, bool):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return default
        low, high = _RANGES.get(key, (float("-inf"), float("inf")))
        if not (low <= float(value) <= high):
            return default
        return float(value) if isinstance(default, float) else int(value)
    if isinstance(default, str):
        return value if isinstance(value, str) else default
    if isinstance(default, list):
        if not isinstance(value, list):
            return list(default)
        return [item for item in value if isinstance(item, str)][:MAX_RECENT_FILES]
    if isinstance(default, dict):
        if not isinstance(value, dict):
            return dict(default)
        cleaned = {}
        for name, volume in value.items():
            if not isinstance(name, str):
                continue
            if isinstance(volume, bool) or not isinstance(volume, (int, float)):
                continue
            cleaned[name] = min(2.0, max(0.0, float(volume)))
        return cleaned
    return default


def sanitize(raw: Any) -> Dict[str, Any]:
    """Return a complete, type-safe settings dict built from ``raw``.

    Unknown keys are dropped, wrong types fall back to the default, numbers are
    clamped to the ranges the sliders expose, and paths that no longer exist are
    cleared so a stale file cannot point processing at a missing track.
    """
    result = dict(DEFAULTS)
    if not isinstance(raw, dict):
        return result
    for key in _PERSISTED:
        if key in raw:
            result[key] = _coerce(key, raw[key])

    for key in ("last_input", "last_output", "mix_output_path"):
        path = result.get(key) or ""
        if path and not Path(path).exists():
            result[key] = ""

    recent = []
    for item in result.get("recent_files", []):
        if Path(item).exists() and item not in recent:
            recent.append(item)
    result["recent_files"] = recent[:MAX_RECENT_FILES]
    return result


class SettingsStore:
    """Load and save the settings file, never raising on bad input."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path is not None else default_settings_path()
        self.error: Optional[str] = None

    def load(self) -> Dict[str, Any]:
        """Return stored settings, or defaults when the file is missing/bad."""
        self.error = None
        try:
            with open(self.path, encoding="utf-8") as handle:
                raw = json.load(handle)
        except FileNotFoundError:
            return dict(DEFAULTS)
        except (OSError, ValueError) as exc:
            # A truncated or hand-broken JSON must not stop the app from
            # starting: report it once and fall back to defaults.
            self.error = f"Настройки не прочитаны ({exc}); используются значения по умолчанию"
            return dict(DEFAULTS)
        if isinstance(raw, dict):
            raw = raw.get("settings", raw)
        return sanitize(raw)

    def save(self, settings: Dict[str, Any]) -> bool:
        """Write ``settings`` atomically; return False when that fails."""
        self.error = None
        payload = {
            "version": SETTINGS_VERSION,
            "settings": sanitize(settings),
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Write to a temporary file in the same directory, then replace:
            # a crash mid-write leaves the previous good settings intact.
            handle = tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=self.path.parent,
                prefix=".settings-", suffix=".tmp", delete=False,
            )
            try:
                with handle:
                    json.dump(payload, handle, ensure_ascii=False, indent=2)
                os.replace(handle.name, self.path)
            except Exception:
                try:
                    os.unlink(handle.name)
                except OSError:
                    pass
                raise
        except OSError as exc:
            self.error = f"Настройки не сохранены: {exc}"
            return False
        return True

    def push_recent(self, settings: Dict[str, Any], path: str) -> Dict[str, Any]:
        """Return ``settings`` with ``path`` moved to the front of the list."""
        if not path:
            return settings
        existing: Iterable[str] = settings.get("recent_files", [])
        recent = [path] + [item for item in existing if item != path]
        updated = dict(settings)
        updated["recent_files"] = recent[:MAX_RECENT_FILES]
        return updated
