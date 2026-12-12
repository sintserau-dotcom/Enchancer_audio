import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from core.separator import AIStemSeparator
from shared.audio_io import write_audio


class _FakeModel:
    samplerate = 44100
    audio_channels = 2
    sources = ["vocals", "drums", "bass", "other"]
    segment = 10

    def to(self, _device):
        return self

    def eval(self):
        return self


class SeparatorTests(unittest.TestCase):
    def test_surround_input_is_rejected_before_demucs_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "surround.wav"
            output = root / "separated"
            write_audio(source, np.zeros((1000, 6), dtype=np.float32), 44100)

            torch = types.ModuleType("torch")
            torch.__version__ = "test-double"
            torch.cuda = SimpleNamespace(is_available=lambda: False)
            demucs = types.ModuleType("demucs")
            demucs.__path__ = []
            pretrained = types.ModuleType("demucs.pretrained")
            pretrained.get_model = lambda name: _FakeModel()
            apply = types.ModuleType("demucs.apply")
            apply.apply_model = lambda *args, **kwargs: self.fail(
                "inference must not run for unsupported surround input"
            )

            fake_modules = {
                "torch": torch,
                "demucs": demucs,
                "demucs.pretrained": pretrained,
                "demucs.apply": apply,
            }
            with patch.dict(sys.modules, fake_modules):
                with self.assertRaisesRegex(ValueError, "6 channels.*expects 2"):
                    AIStemSeparator(str(source), str(output)).separate()

            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
