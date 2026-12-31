"""Desktop regression checks. Build with python -m pico_scribe.build first."""
import csv
import ctypes
import hashlib
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

import pico_scribe
from . import cpu, Transcriber
from ._generated import nano, studio_server

ROOT = Path(__file__).resolve().parents[1]


class DesktopTest(unittest.TestCase):
    def test_boundaries_keep_every_sample(self):
        for n in (0, 640, 256000, 256001, 512001, 560000):
            pcm = np.arange(n, dtype=np.float32)
            parts = list(cpu.segments(pcm))
            self.assertTrue(all(480 <= len(x) <= 256000 for x in parts))
            if n:
                np.testing.assert_array_equal(np.concatenate(parts), pcm)

    def test_fallback_and_close(self):
        with (patch.object(pico_scribe.sys, "platform", "linux"),
              patch.object(Path, "is_file", return_value=True),
              patch("setup_model.matches", return_value=True),
              patch.object(nano, "Transcriber", side_effect=pico_scribe.CUDAUnavailable("no driver")) as driver,
              patch.object(cpu, "CPU") as build):
            with Transcriber() as asr:
                driver.assert_called_once()
                self.assertEqual(asr.backend, "cpu")
                build.return_value.transcribe_pcm.return_value = "example"
                self.assertEqual(asr.transcribe_pcm([0]), "example")
            asr.close()
            build.return_value.close.assert_called_once()
            with self.assertRaises(RuntimeError):
                asr.transcribe_pcm([0])

    def test_bad_weights_are_not_a_driver_failure(self):
        with (patch.object(pico_scribe.sys, "platform", "linux"),
              patch.object(Path, "is_file", return_value=True),
              patch("setup_model.matches", return_value=True),
              patch.object(nano, "Transcriber", side_effect=ValueError("damaged")),
              patch.object(cpu, "CPU") as build):
            with self.assertRaisesRegex(ValueError, "damaged"):
                Transcriber()
            build.assert_not_called()

    def test_ranker_corruption_is_not_a_fallback(self):
        with (patch.object(pico_scribe.sys, "platform", "linux"),
              patch.object(Path, "is_file", return_value=True),
              patch("setup_model.matches", return_value=False),
              patch.object(cpu, "CPU") as build):
            with self.assertRaisesRegex(ValueError, "ranker.bin"):
                Transcriber()
            build.assert_not_called()

    def test_model_io_is_not_a_driver_failure(self):
        with (patch.object(pico_scribe.sys, "platform", "linux"),
              patch.object(Path, "is_file", return_value=True),
              patch("setup_model.matches", return_value=True),
              patch.object(nano, "Transcriber", side_effect=OSError("missing metadata")),
              patch.object(cpu, "CPU") as build):
            with self.assertRaisesRegex(OSError, "missing metadata"):
                Transcriber()
            build.assert_not_called()

    def test_cuda_failure_during_inference_is_propagated(self):
        with (patch.object(pico_scribe.sys, "platform", "linux"),
              patch.object(Path, "is_file", return_value=True),
              patch("setup_model.matches", return_value=True),
              patch.object(nano, "Transcriber") as gpu,
              patch.object(cpu, "CPU") as build):
            gpu.return_value.transcribe_pcm.side_effect = pico_scribe.CUDAUnavailable("lost device")
            with Transcriber() as asr, self.assertRaisesRegex(RuntimeError, "lost device"):
                asr.transcribe_pcm([0])
            build.assert_not_called()

    def test_reject_cross_thread_access(self):
        from concurrent.futures import ThreadPoolExecutor
        with patch.object(pico_scribe, "_select", return_value=("cpu", unittest.mock.Mock())):
            with Transcriber() as asr, ThreadPoolExecutor(1) as executor:
                with self.assertRaisesRegex(RuntimeError, "thread"):
                    executor.submit(asr.transcribe_pcm, [0]).result()

    def test_native_library(self):
        # Only use invalid-file and invalid-input paths without installed weights.
        with tempfile.TemporaryDirectory() as temp:
            model = Path(temp) / "Nano.bin"
            model.write_bytes(b"truncated")
            with patch.object(cpu.setup_model, "PORTABLE", Path(temp)):
                with self.assertRaisesRegex(ValueError, "Nano.bin"):
                    cpu.CPU()
            lib = ctypes.CDLL(str(cpu.library_path()))
            self.assertEqual(lib.pico_scribe_last_offload(), 0)
            pcm = (ctypes.c_float * 480)()
            out = ctypes.create_string_buffer(b"stale")
            self.assertEqual(lib.pico_scribe_transcribe(os.fsencode(model), pcm,
                             ctypes.c_size_t(480), out, ctypes.c_size_t(len(out))), -2)
            self.assertEqual(out.value, b"")
        if pico_scribe.sys.platform == "linux":
            self.assertGreater(studio_server.working_set_bytes(), 0)

    @unittest.skipUnless(os.environ.get("PICO_SCRIBE_CLIPS"), "Set PICO_SCRIBE_CLIPS to verify real audio")
    def test_recordings(self):
        folder = Path(os.environ["PICO_SCRIBE_CLIPS"])
        with (ROOT / "benchmarks/utterances.csv").open() as stream:
            refs = {r["id"]: r for r in csv.DictReader(stream)}
        with Transcriber() as asr:
            if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
                self.assertEqual(asr.backend, "cpu")
            for uid in ("1320-122617-0027", "260-123288-0006", "8280-266249-0017"):
                path = folder / (uid + ".flac")
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), refs[uid]["flac_sha256"])
                words = re.sub(r"[^a-z ]", "", asr(path).lower())
                self.assertEqual(hashlib.sha256(words.encode()).hexdigest(), refs[uid]["reference_sha256"])
            self.assertEqual(asr.transcribe_pcm(np.zeros(560000, np.float32)), "")
            for bad in ([np.nan], [np.inf], [[0.1]], np.zeros(560001, np.float32)):
                with self.assertRaises(ValueError):
                    asr.transcribe_pcm(bad)
            audio, rate = sf.read(path, dtype="float32")
            self.assertEqual(rate, 16000)
            long = np.concatenate([audio, np.zeros(192000, np.float32), audio])
            self.assertGreater(len(long), 256000)
            self.assertEqual(re.sub(r"[^a-z ]", "", asr.transcribe_pcm(long).lower()), f"{words} {words}")


if __name__ == "__main__":
    unittest.main()
