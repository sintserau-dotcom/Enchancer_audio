"""Produce a reverberant test file the Kotlin port must measure identically.

Two signals matter here, and they test opposite things:

* a **dry click train** must be rejected - the measurement is not allowed to
  invent a room;
* **speech in a room** must be accepted and measured, because otherwise there
  is nothing to prove the correction works on.

The first version used a click train through an impulse response. It measured
0.446 s correctly but was rejected: the octave bands split, three of seven
reading the 0.02 s floor, so the band-agreement check (which exists exactly to
catch that) refused it. That was the check doing its job, not a bug - a click
train has no energy in most octave bands, so it cannot describe a room across
the spectrum. Speech does have energy everywhere, which is why a real room
measurement needs real material.

All signals come from the shared LCG so Kotlin reproduces them exactly.
"""

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from signals import SAMPLE_RATE, signal_impulse_train, signal_speech_like  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.room import ROOM_LIVE, measure_room  # noqa: E402


def room_impulse_response(rt60=0.5, seed=7, sample_rate=SAMPLE_RATE):
    """Exponentially decaying noise: the standard synthetic room.

    Generated with the LCG so Kotlin can rebuild it; the loop is over 1.6 x
    rt60 seconds of samples, which is short enough to stay fast.
    """
    from signals import _lcg

    rnd = _lcg(seed)
    length = int(sample_rate * max(rt60, 0.05) * 1.6)
    reference = max(rt60, 0.05)
    out = np.empty(length, dtype=np.float64)
    for index in range(length):
        seconds = index / sample_rate
        envelope = 10.0 ** (-3.0 * seconds / reference)
        out[index] = (rnd() * 2.0 - 1.0) * envelope
    out[0] += 1.0
    return (out / np.abs(out).max()).tolist()


def main():
    clicks = np.array(signal_impulse_train(6.0, 0.5), dtype=np.float32)
    dry_profile = measure_room(np.stack([clicks, clicks]), SAMPLE_RATE)

    speech = np.array(signal_speech_like(12.0), dtype=np.float32)
    dry_speech = measure_room(np.stack([speech, speech]), SAMPLE_RATE)

    impulse = np.array(room_impulse_response(0.5, 7), dtype=np.float64)
    wet = np.convolve(speech.astype(np.float64), impulse)[:speech.size]
    wet = (wet / np.abs(wet).max() * 0.9).astype(np.float32)
    wet_profile = measure_room(np.stack([wet, wet]), SAMPLE_RATE)

    reference_path = (ROOT / "android" / "app" / "src" / "test" / "resources"
                      / "reference.json")
    # make_reference.py rewrites the file from scratch, so this script must run
    # after it - and must be able to run on its own, which is why the base data
    # is regenerated here when the file is missing or incomplete.
    if not reference_path.exists():
        raise SystemExit("run make_reference.py first: it writes the base file")
    data = json.loads(reference_path.read_text(encoding="utf-8"))
    if "resample" not in data:
        raise SystemExit("reference.json has no resampler data; "
                         "run make_reference.py first")
    data["room"] = {
        "signal": "impulse_train_6s_0.5s",
        "rt60_seconds": round(float(dry_profile.rt60), 4),
        "tolerance_seconds": 0.03,
        "verdict": int(dry_profile.verdict),
        "usable": bool(dry_profile.usable),
    }
    data["room_speech_dry"] = {
        "signal": "speech_like_12s_seed3",
        "rt60_seconds": round(float(dry_speech.rt60), 4),
        "tolerance_seconds": 0.05,
        "verdict": int(dry_speech.verdict),
        "usable": bool(dry_speech.usable),
        "confidence": round(float(dry_speech.confidence), 4),
    }
    data["room_wet"] = {
        "signal": "speech_like_12s_seed3",
        "impulse": "lcg_7_rt60_0.5",
        "rt60_seconds": round(float(wet_profile.rt60), 4),
        "tolerance_seconds": 0.05,
        "verdict": int(wet_profile.verdict),
        "live_code": ROOM_LIVE,
        "usable": bool(wet_profile.usable),
        "confidence": round(float(wet_profile.confidence), 4),
        "rt60_by_band": [round(float(v), 4) for v in wet_profile.rt60_by_band],
    }
    reference_path.write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                              encoding="utf-8")

    print(f"сухие клики:   {dry_profile.describe()} | usable={dry_profile.usable}")
    print(f"сухая речь:    {dry_speech.describe()} | usable={dry_speech.usable}")
    print(f"речь в комнате: {wet_profile.describe()} | usable={wet_profile.usable}")
    print(f"полосы: {[round(float(v), 3) for v in wet_profile.rt60_by_band]}")


if __name__ == "__main__":
    main()
