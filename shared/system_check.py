import importlib
import platform
import sys


def run_system_check():
    modules = [
        "librosa",
        "matplotlib",
        "noisereduce",
        "numpy",
        "pyloudnorm",
        "pedalboard",
        "pygame",
        "scipy",
        "soundfile",
        "torch",
        "torchaudio",
        "demucs",
        "tkinter",
    ]
    report = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "modules": {},
    }
    for name in modules:
        try:
            mod = importlib.import_module(name)
            report["modules"][name] = getattr(mod, "__version__", "ok")
        except Exception as exc:
            report["modules"][name] = f"ERROR: {exc}"
    return report
