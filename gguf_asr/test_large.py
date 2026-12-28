"""Synthetic checks. The accelerated path must agree with the portable matrix product."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .__main__ import clips
from .large import Large
from .matrix import Matrix, TokenRows, native


class TestDecoder(unittest.TestCase):
    def test_shared_vocabulary(self):
        w = torch.arange(32 * 64).view(32, 64).to(torch.int8)
        scales = torch.arange(32, dtype=torch.float32) / 50
        pack = w.view(2, 16, 16, 4).transpose(1, 2).contiguous()
        ids = torch.tensor([[0, 7, 23, 16, 31], [15, 0, 14, 22, 9]])
        head = Matrix(pack, scales, None, False, None)
        self.assertTrue(torch.equal(head.unpack(), w))
        self.assertTrue(
            torch.equal(TokenRows(head)(ids), (w.float() * scales[:, None])[ids])
        )

    def test_projection(self):
        g = torch.Generator().manual_seed(801)
        lib = native()
        if not lib:
            self.skipTest("Accelerator unavailable")
        for k in (8, 1024, 1280, 3840, 4096):
            w = torch.randint(
                -127, 128, (6, k // 4, 16, 4), dtype=torch.int8, generator=g
            )
            scales = torch.rand(96, generator=g) * 0.001
            bias = torch.randn(96, generator=g)
            for conv in (False, True):
                fast = Matrix(w, scales, bias, conv, lib)
                fallback = Matrix(w, scales, bias, conv, None)
                for rows in range(1, 14):
                    x = torch.randn((1, rows, k), generator=g)
                    if rows > 2:
                        x[0, 0] = 0
                    if conv:
                        x = x.transpose(1, 2)
                    torch.testing.assert_close(
                        fast(x), fallback(x), atol=1e-5, rtol=1e-5
                    )

    def test_bad_input(self):
        with tempfile.TemporaryDirectory() as folder:
            dst = Path(folder) / "invalid.gguf"
            dst.write_bytes(b"GGUF")
            with self.assertRaises(ValueError):
                Large(dst)

    def test_whole_recording(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "two.wav"
            a = np.zeros((16000 * 33, 2), dtype=np.float32)
            a[:, 1] = np.linspace(0.0, 0.9, len(a), dtype=np.float32)
            sf.write(path, a, 16000, subtype="FLOAT")
            blocks = list(clips(path))
            self.assertTrue(all(480 <= len(chunk) <= 256000 for chunk in blocks))
            np.testing.assert_array_equal(np.concatenate(blocks), a[:, 1] * 0.5)
            sf.write(path, a[:48000], 48000, subtype="FLOAT")
            self.assertEqual(len(next(clips(path))), 16000)
            sf.write(path, a[:100], 16000, subtype="FLOAT")
            with self.assertRaises(ValueError):
                list(clips(path))


if __name__ == "__main__":
    unittest.main()
