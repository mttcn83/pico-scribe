"""Check SDK-only model installation without downloading release assets."""
import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import setup_model


class SDKInstallTest(unittest.TestCase):
    data = b"test model"

    def setUp(self):
        temp = self.enterContext(TemporaryDirectory())
        out = Path(temp) / "portable"
        out.mkdir()
        self.model = out / "Nano.bin"
        info = {"bytes": len(self.data), "sha256": hashlib.sha256(self.data).hexdigest()}
        self.enterContext(patch.object(setup_model, "PORTABLE", out))
        self.enterContext(patch.dict(setup_model.MANIFEST["files"], {"Nano.bin": info}))
        self.download = self.enterContext(patch.object(setup_model, "urlopen"))
        self.enterContext(patch.object(setup_model.subprocess, "run", side_effect=AssertionError))

    def test_only_downloads_the_model_once(self):
        self.download.return_value = BytesIO(self.data)
        setup_model.install_sdk()
        setup_model.install_sdk()
        self.download.assert_called_once()
        self.assertEqual(self.download.call_args.args[0].full_url, setup_model.BASE + "Nano.bin")
        self.assertEqual(self.model.read_bytes(), self.data)
        self.assertEqual(list(self.model.parent.iterdir()), [self.model])

    def test_offline(self):
        source = self.model.parent.parent / self.model.name
        source.write_bytes(self.data)
        setup_model.install_sdk(source.parent)
        self.download.assert_not_called()
        self.assertEqual(self.model.read_bytes(), self.data)

    def test_rejects_short_corrupt_and_oversized_downloads(self):
        for data in (self.data[:-1], b"!" * len(self.data), self.data + b"!"):
            with self.subTest(data=data):
                self.download.return_value = BytesIO(data)
                with self.assertRaises(ValueError):
                    setup_model.install_sdk()
                self.assertEqual(list(self.model.parent.iterdir()), [])

    def test_interrupted_transfer(self):
        self.download.return_value.__enter__.return_value.read.side_effect = [b"test", TimeoutError]
        with self.assertRaises(TimeoutError):
            setup_model.install_sdk()
        self.assertEqual(list(self.model.parent.iterdir()), [])

    def test_leaves_other_weights_alone(self):
        self.model.write_bytes(b"x" * len(self.data))
        with self.assertRaises(FileExistsError):
            setup_model.install_sdk()
        self.download.assert_not_called()
        self.assertEqual(self.model.read_bytes(), b"x" * len(self.data))

    def test_rejects_dangling_link(self):
        self.model.symlink_to("another-model")
        with self.assertRaises(FileExistsError):
            setup_model.install_sdk()
        self.download.assert_not_called()
        self.assertTrue(self.model.is_symlink())
