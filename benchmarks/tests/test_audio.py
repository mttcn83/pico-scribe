"""Validation tests using tiny byte fixtures without a model or audio library."""

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks import protocol


class InputChecks(unittest.TestCase):
    def test_reject_changed_manifest(self):
        with (
            tempfile.TemporaryDirectory() as work,
            patch.object(protocol, "HERE", Path(work)),
        ):
            (Path(work) / "utterances.csv").write_bytes(b"incomplete")
            with self.assertRaisesRegex(ValueError, "Different timing manifest"):
                protocol.manifest()

    def test_verify_rejects_changed_labels_audio_and_format(self):
        row = {
            "id": "example",
            "frames": 160,
            "flac_sha256": hashlib.sha256(b"audio").hexdigest(),
            "reference_sha256": hashlib.sha256(b"reference").hexdigest(),
        }
        info = SimpleNamespace(samplerate=16000, channels=1, frames=160)
        module = SimpleNamespace(info=lambda _: info)
        with (
            tempfile.TemporaryDirectory() as work,
            patch.dict(sys.modules, {"soundfile": module}),
            patch.object(protocol, "manifest", return_value=[row]),
        ):
            folder = Path(work)
            audio = folder / "example.flac"
            label = folder / "example.txt"
            audio.write_bytes(b"audio")
            with self.assertRaises(FileNotFoundError):
                protocol.verify_audio(folder)
            label.write_bytes(b"reference")
            protocol.verify_audio(folder)
            label.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Changed reference"):
                protocol.verify_audio(folder)
            label.write_bytes(b"reference")
            info.frames = 161
            with self.assertRaisesRegex(ValueError, "Wrong FLAC format"):
                protocol.verify_audio(folder)
            info.frames = 160
            audio.write_bytes(b"altered")
            with self.assertRaisesRegex(ValueError, "Changed audio"):
                protocol.verify_audio(folder)
