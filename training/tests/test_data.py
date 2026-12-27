from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import soundfile as sf

from training.__main__ import parser, run
from training.data import audit, augment, batches, groups


class TestSpeechData(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.train = self.folder / "train.jsonl"
        self.dev = self.folder / "dev.jsonl"
        self.row = dict(id="a", speaker="one", text="A test.", split="train", audio="a.wav")
        self.other = dict(id="b", speaker="two", text="A test.", split="dev", audio="b.flac")
        self.write(self.train, self.row)
        self.write(self.dev, self.other)
        x = np.sin(np.arange(16000) * 0.113) * 0.35
        sf.write(self.folder / "a.wav", x, 16000)
        y = np.sin(np.arange(8000) * 0.193) * 0.15
        sf.write(self.folder / "b.flac", np.stack([y, y], axis=1), 8000)

    def write(self, path, *rows):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def test_valid_and_reproducible(self):
        rows, report = audit(self.train, self.dev)
        self.assertEqual(report["train"]["known_speakers"], 1)
        self.assertEqual(report["held_out"]["clips"], 1)
        self.assertEqual(rows[0].load().shape, (16000,))
        a = augment(rows[0].load(), 1234)
        b = augment(rows[0].load(), 1234)
        np.testing.assert_array_equal(a, b)
        self.assertTrue(np.isfinite(a).all() and np.abs(a).max() <= 1)

    def test_duplicates_and_overlap(self):
        for key, value in [("id", "a"), ("speaker", "one"), ("audio", "a.wav")]:
            self.write(self.dev, dict(self.other, **{key: value}))
            with self.assertRaisesRegex(ValueError, "Overlap"):
                audit(self.train, self.dev)
        self.write(self.train, self.row, dict(self.row, id="b"))
        with self.assertRaisesRegex(ValueError, "Duplicate audio"):
            audit(self.train)

    def test_bad_rows_are_rejected(self):
        for field, value in [
            ("split", "test"), ("text", "<|endoftext|>"), ("text", "  "),
            ("audio", "../a.wav"), ("audio", "https://example.invalid/a.wav"),
            ("pool", "validation"),
        ]:
            with self.subTest(field=field):
                self.write(self.train, dict(self.row, **{field: value}))
                with self.assertRaisesRegex(ValueError, "line 1"):
                    audit(self.train)

    def test_changed_audio_and_silence(self):
        rows, _ = audit(self.train)
        sf.write(self.folder / "a.wav", np.cos(np.arange(16000)) * 0.5, 16000)
        with self.assertRaisesRegex(ValueError, "changed"):
            rows[0].load()
        sf.write(self.folder / "a.wav", np.zeros(16000), 16000)
        with self.assertRaisesRegex(ValueError, "No signal"):
            audit(self.train)

    def test_mixed_sampling(self):
        aux = dict(self.other, pool="auxiliary", split="train")
        self.write(self.train, self.row, aux)
        rows, _ = audit(self.train)
        self.assertEqual(rows[1].load().shape, (16000,))
        self.assertEqual(len(groups(rows, 4, 10, 1)), 2)
        args = parser().parse_args(["train", "--data", "x", "--output", "y"])
        runs = []
        for _ in range(2):
            draws = batches(rows, args)
            runs.append([[x.id for x in next(draws)] for _ in range(8)])
        self.assertEqual(runs[0], runs[1])
        self.assertTrue(all(set(batch) == {"a", "b"} for batch in runs[0]))

    def test_focus_requires_explicit_training_opt_in(self):
        cmd = ["train", "--data", "x", "--output", "y"]
        self.assertFalse(parser().parse_args(cmd).anchor_body)
        for other in (["verify"], ["check-data", "--data", "x"],
                      ["export", "--adapter", "x", "--output", "y"]):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parser().parse_args(other + ["--anchor-body"])
        with self.assertRaisesRegex(ValueError, "--held-out"):
            run(parser().parse_args(cmd + ["--anchor-body"]))
        for value in ("0", "1"):
            with self.assertRaisesRegex(ValueError, "--teacher"):
                run(parser().parse_args(cmd + ["--anchor-body", "--teacher", value]))
        self.write(self.train, dict(self.row, verified_cut=True, parent_id="source-a"))
        ordinary, _ = audit(self.train, self.dev)
        self.assertFalse(ordinary[0].verified_cut)
        marked, report = audit(self.train, self.dev, anchor_body=True)
        self.assertTrue(marked[0].verified_cut)
        self.assertEqual(report["train"]["verified_cuts"], 1)

    def test_unverified_or_leaked_cuts_are_rejected(self):
        cut = dict(self.row, verified_cut=True, parent_id="source-a")
        for changes in ({"verified_cut": "true"}, {"verified_cut": False},
                        {"speaker": None}, {"parent_id": None}, {"parent_id": "a"},
                        {"parent_id": "b"}):
            self.write(self.train, dict(cut, **changes))
            with self.assertRaises(ValueError):
                audit(self.train, self.dev, anchor_body=True)
        self.write(self.train, cut)
        for changes in ({"verified_cut": True}, {"speaker": None},
                        {"parent_id": "source-a"}, {"parent_id": "a"}):
            self.write(self.dev, dict(self.other, **changes))
            with self.assertRaises(ValueError):
                audit(self.train, self.dev, anchor_body=True)


if __name__ == "__main__":
    unittest.main()
