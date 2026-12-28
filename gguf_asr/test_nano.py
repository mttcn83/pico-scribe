"""Verify the Nano GGUF layout and compare its native output with the raw SDK."""

import argparse
import csv
import ctypes as ct
import hashlib
import json
import os
import re
import tempfile
import unittest
from pathlib import Path

import gguf
import numpy as np
import soundfile as sf

from . import nano

FIXTURES = ("1320-122617-0027", "260-123288-0006", "8280-266249-0017")


class TestNano(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not hasattr(cls, "paths"):
            raise unittest.SkipTest("Use python -m gguf_asr.test_nano MODEL RAW CLIPS")
        cls.model = nano.Pico(cls.paths.model)

    def test_banks(self):
        reader = gguf.GGUFReader(self.paths.model)
        self.assertEqual(reader.fields["general.architecture"].contents(), nano.ARCH)
        self.assertEqual(
            reader.fields["pico.source.sha256"].contents(), nano.RAW_SHA256
        )
        self.assertEqual(reader.fields["pico.sample_rate"].contents(), 16000)
        vocab = json.loads((nano.SOURCE / "vocab.json").read_bytes())
        self.assertEqual(reader.fields["tokenizer.ggml.tokens"].contents(), vocab)
        native = json.loads((nano.SOURCE / "native.json").read_bytes())
        self.assertEqual(
            json.loads(reader.fields["pico.file.native.json"].contents()), native
        )
        self.assertEqual(len(reader.tensors), 26)
        offset = nano.DATA_OFFSET
        payload = hashlib.sha256()
        for bank, tensor, (size, digest) in zip(
            nano.BANKS, reader.tensors, native["blocks"], strict=True
        ):
            self.assertEqual(tensor.name, bank)
            self.assertEqual(tensor.tensor_type, gguf.GGMLQuantizationType.I8)
            self.assertEqual(tensor.data_offset, offset)
            self.assertEqual(tensor.data.shape, (size,))
            self.assertEqual(hashlib.sha256(tensor.data).hexdigest(), digest)
            payload.update(tensor.data)
            offset += size
        self.assertEqual(offset, self.paths.model.stat().st_size)
        self.assertEqual(payload.hexdigest(), nano.RAW_SHA256)

    def test_inputs(self):
        for n in (480, 256000):
            self.assertEqual(self.model.transcribe(np.zeros(n, dtype=np.float32)), "")
        for shape in (479, 256001, (480, 1)):
            with self.assertRaises(ValueError):
                self.model.transcribe(np.zeros(shape, dtype=np.float32))
        with self.assertRaises(ValueError):
            self.model.transcribe(np.zeros(480, dtype=np.int16))
        for sample in (np.nan, np.inf, -1.01, 1.01):
            with self.assertRaises(ValueError):
                self.model.transcribe(np.full(480, sample, dtype=np.float32))

    def test_reject_damaged_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "damaged.gguf"
            with path.open("wb") as f:
                f.write(b"GGUF")
            with self.assertRaisesRegex(ValueError, "size"):
                nano.Pico(path)
            with path.open("r+b") as f:
                f.truncate(self.paths.model.stat().st_size)
            with self.assertRaisesRegex(ValueError, "checksum"):
                nano.Pico(path)
            with self.assertRaises(FileExistsError):
                nano.convert(self.paths.raw, path)

    def test_speech_matches_sdk(self):
        from sdk.generate import generate

        with self.paths.raw.open("rb") as f:
            self.assertEqual(
                hashlib.file_digest(f, "sha256").hexdigest(), nano.RAW_SHA256
            )
        with (nano.ROOT / "benchmarks/utterances.csv").open() as data:
            rows = {row["id"]: row for row in csv.DictReader(data)}
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp) / ("raw" + nano.LIBRARY.suffix)
            nano._compile(generate(), lib)
            raw = ct.CDLL(str(lib)).pico_scribe_transcribe
            raw.argtypes = [
                ct.c_char_p,
                ct.POINTER(ct.c_float),
                ct.c_size_t,
                ct.c_char_p,
                ct.c_size_t,
            ]
            raw.restype = ct.c_int
            for uid in FIXTURES:
                with self.subTest(clip=uid):
                    clip = self.paths.clips / (uid + ".flac")
                    self.assertEqual(
                        hashlib.sha256(clip.read_bytes()).hexdigest(),
                        rows[uid]["flac_sha256"],
                    )
                    audio, rate = sf.read(clip, dtype="float32")
                    self.assertEqual((rate, audio.ndim), (16000, 1))
                    out = ct.create_string_buffer(8192)
                    ptr = audio.ctypes.data_as(ct.POINTER(ct.c_float))
                    self.assertEqual(
                        raw(
                            os.fsencode(self.paths.raw), ptr, audio.size, out, len(out)
                        ),
                        0,
                    )
                    text = self.model.transcribe(audio)
                    self.assertEqual(text.encode(), out.value)
                    words = re.sub(r"[^a-z ]", "", text.lower())
                    self.assertEqual(
                        hashlib.sha256(words.encode()).hexdigest(),
                        rows[uid]["reference_sha256"],
                    )
                    print(
                        uid,
                        "SDK and GGUF match",
                        hashlib.sha256(out.value).hexdigest(),
                        flush=True,
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("raw", type=Path)
    parser.add_argument("clips", type=Path)
    TestNano.paths = parser.parse_args()
    unittest.main(argv=["gguf_asr.test_nano"], verbosity=2)
