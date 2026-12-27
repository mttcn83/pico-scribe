"""Check the shared library ABI, optionally including three pinned LibriSpeech clips."""
import argparse
import csv
import ctypes as c
import hashlib
import json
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
        result = lib.pico_scribe_transcribe(bytes(path), self.pcm, samples, self.buf, capacity)
        if result and capacity:
            self.assertEqual(self.buf.value, b"")
        return result

    def test_contract(self):
        self.assertEqual(self.call(b"", 480), -1)
        self.assertEqual(self.call(b"missing", 479), -1)
        self.assertEqual(self.call(b"missing", 256001), -1)
        self.assertEqual(self.call(b"missing", 480, 0), -3)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "invalid.bin"
            self.assertEqual(self.call(path), -2)
            path.write_bytes(b"truncated")
            self.assertEqual(self.call(path), -2)

    def test_speech(self):
        if not args.clips:
            self.skipTest("Pass --clips and --model for speech regression")
        import soundfile as sf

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
    unittest.main(argv=["sdk/test.py"], verbosity=2)
