"""Ready-made settings for the jobs people actually open the app for.

The restoration and enhancement tabs exposed only bare sliders: to clean up a
voice memo you had to know that noise reduction wants 0.6, that a gate at -20 dB
removes room rumble without cutting breaths, and that the de-esser helps before
the EQ adds brightness. These presets encode that knowledge, and every value is
inside the range the corresponding slider already allowed -- a preset can never
push a widget out of bounds.

Presets are plain dicts so they are easy to test and easy to keep in sync with
``app.settings``: unknown keys are ignored by the GUI, missing keys keep their
current value.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

__all__ = ["RESTORE_PRESETS", "ENHANCE_PRESETS", "preset_names", "get_preset"]


# Each preset covers only the restoration tab, so applying one never surprises
# the user by also moving EQ sliders they had tuned on another tab.
RESTORE_PRESETS: Dict[str, Dict[str, object]] = {
    "Голос · подкаст": {
        "description": (
            "Речь в комнате: снимает шум и гул, мягкий гейт для пауз, "
            "де-эссер убирает свист на «с» и «ш»."
        ),
        "settings": {
            "noise_reduction": True,
            "noise_prop": 0.7,
            "gate_enabled": True,
            "gate_threshold": -45.0,
            "gate_ratio": 3.0,
            "deesser": True,
        },
    },
    "Голос · улица": {
        "description": (
            "Запись на улице или с телефона: сильнее давит шум, гейт глубже "
            "закрывает паузы. Речь может звучать плотнее — это ожидаемо."
        ),
        "settings": {
            "noise_reduction": True,
            "noise_prop": 0.85,
            "gate_enabled": True,
            "gate_threshold": -35.0,
            "gate_ratio": 5.0,
            "deesser": True,
        },
    },
    "Интервью · 2 микрофона": {
        "description": (
            "Два собеседника с разными микрофонами: умеренное шумоподавление, "
            "гейт только для фона, без де-эссера, чтобы не съесть тембр."
        ),
        "settings": {
            "noise_reduction": True,
            "noise_prop": 0.5,
            "gate_enabled": True,
            "gate_threshold": -50.0,
            "gate_ratio": 2.0,
            "deesser": False,
        },
    },
    "Музыка · бережно": {
        "description": (
            "Тихий шум на записи с музыкой: минимальное вмешательство, "
            "гейт и де-эссер выключены, чтобы не тронуть тихие пассажи."
        ),
        "settings": {
            "noise_reduction": True,
            "noise_prop": 0.3,
            "gate_enabled": False,
            "gate_threshold": -60.0,
            "gate_ratio": 2.0,
            "deesser": False,
        },
    },
    "Запись с телефона": {
        "description": (
            "Диктофон: широкополосный шум и гул. Сильное шумоподавление и "
            "гейт, чтобы убрать шорох в паузах."
        ),
        "settings": {
            "noise_reduction": True,
            "noise_prop": 0.8,
            "gate_enabled": True,
            "gate_threshold": -40.0,
            "gate_ratio": 4.0,
            "deesser": False,
        },
    },
    "Только удалить шум": {
        "description": (
            "Ничего кроме шумоподавления: гейт и де-эссер выключены."
        ),
        "settings": {
            "noise_reduction": True,
            "noise_prop": 0.6,
            "gate_enabled": False,
            "gate_threshold": -60.0,
            "gate_ratio": 2.0,
            "deesser": False,
        },
    },
}


# The enhancement presets cover EQ, compressor, gain, reverb and the limiter.
ENHANCE_PRESETS: Dict[str, Dict[str, object]] = {
    "Ровно · без окраски": {
        "description": (
            "Нейтральный старт: EQ и реверб выключены, лёгкая компрессия и "
            "прозрачный лимитер."
        ),
        "settings": {
            "eq_bass_gain": 0.0,
            "eq_mid_gain": 0.0,
            "eq_high_gain": 0.0,
            "compressor_threshold": -18.0,
            "compressor_ratio": 2.0,
            "output_gain_db": 0.0,
            "reverb_wet": 0.0,
            "reverb_room_size": 0.3,
            "limiter_threshold": -0.5,
        },
    },
    "Голос · разборчивость": {
        "description": (
            "Речь вперёд: чуть меньше низа, акцент на разборчивость 1 кГц, "
            "мягкая компрессия и де-эссер уже включён на вкладке «Восстановление»."
        ),
        "settings": {
            "eq_bass_gain": -3.0,
            "eq_mid_gain": 3.0,
            "eq_high_gain": 2.0,
            "compressor_threshold": -20.0,
            "compressor_ratio": 3.0,
            "output_gain_db": 1.0,
            "reverb_wet": 0.0,
            "reverb_room_size": 0.3,
            "limiter_threshold": -0.5,
        },
    },
    "Подкаст · тёплый": {
        "description": (
            "Низкий приятный тембр для наушников: небольшой подъём низа, "
            "мягкий верх, немного комнаты."
        ),
        "settings": {
            "eq_bass_gain": 2.0,
            "eq_mid_gain": -1.0,
            "eq_high_gain": 1.0,
            "compressor_threshold": -22.0,
            "compressor_ratio": 2.5,
            "output_gain_db": 0.0,
            "reverb_wet": 0.08,
            "reverb_room_size": 0.35,
            "limiter_threshold": -0.5,
        },
    },
    "Музыка · громче": {
        "description": (
            "Плотнее и громче: компрессия 4:1 и лимитер -0.5 дБ. "
            "Громкость растёт, динамика сужается — это слышно на тихих местах."
        ),
        "settings": {
            "eq_bass_gain": 1.0,
            "eq_mid_gain": 0.0,
            "eq_high_gain": 1.0,
            "compressor_threshold": -24.0,
            "compressor_ratio": 4.0,
            "output_gain_db": 2.0,
            "reverb_wet": 0.0,
            "reverb_room_size": 0.3,
            "limiter_threshold": -0.5,
        },
    },
    "Старая запись · живость": {
        "description": (
            "Вялый архив: возвращает верх и тело, компрессия держит уровень. "
            "Шум при этом тоже станет громче — сначала почистите вкладкой "
            "«Восстановление»."
        ),
        "settings": {
            "eq_bass_gain": 1.0,
            "eq_mid_gain": 1.0,
            "eq_high_gain": 4.0,
            "compressor_threshold": -25.0,
            "compressor_ratio": 3.0,
            "output_gain_db": 1.0,
            "reverb_wet": 0.05,
            "reverb_room_size": 0.3,
            "limiter_threshold": -0.5,
        },
    },
}


def preset_names(kind: str) -> List[Tuple[str, str]]:
    """Return ``(name, description)`` pairs for ``kind`` ("restore"/"enhance")."""
    table = _table(kind)
    return [(name, entry["description"]) for name, entry in table.items()]


def get_preset(kind: str, name: str) -> Dict[str, object]:
    """Return the settings dict of preset ``name``.

    Raises ``KeyError`` for an unknown name so a typo in the UI cannot silently
    apply an empty preset and leave the user wondering why nothing changed.
    """
    return dict(_table(kind)[name]["settings"])


def _table(kind: str) -> Dict[str, Dict[str, object]]:
    if kind == "restore":
        return RESTORE_PRESETS
    if kind == "enhance":
        return ENHANCE_PRESETS
    raise ValueError(f"unknown preset kind: {kind!r}")
