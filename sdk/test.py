"""Check the shared library ABI, optionally including three pinned LibriSpeech clips."""
import argparse
import csv
import ctypes as c
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class NativeTest(unittest.TestCase):
    def setUp(self):
        self.buf = c.create_string_buffer(8192)
        self.pcm = (c.c_float * 480)()

    def call(self, path, samples=480, capacity=8192):
        self.buf.value = b"previous text"
        # The SDK accepts UTF-8 paths on Windows and native paths on Unix.
        result = lib.pico_scribe_transcribe(os.fsencode(path), self.pcm, samples, self.buf, capacity)
        if result and capacity:
            self.assertEqual(self.buf.value, b"")
        return result

    def test_contract(self):
        self.assertEqual(lib.pico_scribe_abi_version(), 1)
        self.assertEqual(self.call(b"", 480), -1)
        self.assertEqual(self.call(b"missing", 479), -1)
        self.assertEqual(self.call(b"missing", 256001), -1)
        self.assertEqual(self.call(b"missing", 480, 0), -3)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "invalid.bin"
            self.assertEqual(self.call(path), -2)
            path.write_bytes(b"truncated")
            self.assertEqual(self.call(path), -2)

    def test_pcm16_contract(self):
        data = (c.c_int16 * 960)()
        for channels in (0, 3, 0xffffffff):
            self.buf.value = b"stale"
            self.assertEqual(lib.pico_scribe_transcribe_s16(
                b"missing", data, 480, channels, self.buf, 8192), -1)
            self.assertEqual(self.buf.value, b"")
        for frames in (479, 256001):
            self.assertEqual(lib.pico_scribe_transcribe_s16(
                b"missing", data, frames, 2, self.buf, 8192), -1)
        self.assertEqual(lib.pico_scribe_transcribe_s16(
            b"missing", data, 480, 1, None, 0), -3)
        self.assertEqual(lib.pico_scribe_transcribe_s16(
            b"missing", data, 480, 2, self.buf, 8192), -2)

    def test_model_path_and_silence(self):
        if not args.model.is_file():
            self.skipTest("Pass --model for Unicode path and silence checks")
        with tempfile.TemporaryDirectory(dir=args.model.parent) as temp:
            path = Path(temp) / "音声 café.bin"
            os.link(args.model, path)
            data = (c.c_int16 * 960)()
            self.assertEqual(self.call(path), 0)
            self.assertEqual(lib.pico_scribe_transcribe_s16(
                os.fsencode(path), data, 480, 2, self.buf, 8192), 0)
            self.assertEqual(self.buf.value, b"")

    def test_speech(self):
        if not args.clips:
            self.skipTest("Pass --clips and --model for speech regression")
        import soundfile as sf
        import numpy as np

        manifest = json.loads((ROOT / "release.json").read_text())
        with args.model.open("rb") as model:
            sha = hashlib.file_digest(model, "sha256").hexdigest()
        self.assertEqual(sha, manifest["files"]["Nano.bin"]["sha256"])
        for invalid in [float("nan"), float("inf"), -1.01]:
            self.pcm[0] = invalid
            self.assertEqual(self.call(args.model), -1)
        self.pcm[0] = 0
        self.assertEqual(self.call(args.model), 0)
        self.assertEqual(self.buf.value, b"")
        self.assertEqual(lib.pico_scribe_last_offload(), 0)
        with (ROOT / "benchmarks/utterances.csv").open() as data:
            rows = {row["id"]: row for row in csv.DictReader(data)}
        for uid in ("1320-122617-0027", "260-123288-0006", "8280-266249-0017"):
            with self.subTest(clip=uid):
                clip = args.clips / (uid + ".flac")
                row = rows[uid]
                self.assertEqual(hashlib.sha256(clip.read_bytes()).hexdigest(), row["flac_sha256"])
                pcm, rate = sf.read(clip, dtype="float32")
                self.assertEqual((rate, pcm.ndim), (16000, 1))
                self.pcm = pcm.ctypes.data_as(c.POINTER(c.c_float))
                self.assertEqual(self.call(args.model, len(pcm)), 0)
                words = re.sub(r"[^a-z ]", "", self.buf.value.decode().lower())
                self.assertEqual(hashlib.sha256(words.encode()).hexdigest(), row["reference_sha256"])
                if uid == "260-123288-0006":
                    i16, _ = sf.read(clip, dtype="int16")
                    for channels, frames in (
                        (1, i16), (2, np.column_stack((i16, i16))),
                        (2, np.column_stack((i16, -i16))),
                    ):
                        status = lib.pico_scribe_transcribe_s16(
                            os.fsencode(args.model), frames.ctypes.data_as(c.POINTER(c.c_int16)),
                            len(frames), channels, self.buf, len(self.buf))
                        self.assertEqual(status, 0)
                        result = re.sub(r"[^a-z ]", "", self.buf.value.decode().lower())
                        self.assertEqual(result, words)
        self.assertEqual(self.call(args.model, len(pcm), 1), -3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--model", type=Path, default=ROOT / "runtime/portable/Nano.bin")
    parser.add_argument("--clips", type=Path)
    args = parser.parse_args()
    lib = c.CDLL(str(args.library.resolve()))
    lib.pico_scribe_transcribe.argtypes = [
        c.c_char_p, c.POINTER(c.c_float), c.c_size_t, c.c_char_p, c.c_size_t,
    ]
    lib.pico_scribe_last_offload.argtypes = []
    lib.pico_scribe_abi_version.argtypes = []
    lib.pico_scribe_transcribe_s16.argtypes = [
        c.c_char_p, c.POINTER(c.c_int16), c.c_size_t, c.c_uint, c.c_char_p, c.c_size_t,
    ]
    unittest.main(argv=["sdk/test.py"], verbosity=2)
