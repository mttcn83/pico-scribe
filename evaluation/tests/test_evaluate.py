"""CPU checks using temporary recordings and a deterministic recognizer stand-in."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from evaluation import evaluate as ev


class Scores(unittest.TestCase):
    def test_case_and_compatibility_folding_preserves_words(self):
        row = ev.score("I’m HERE, here! ２", "i'm here here 2")
        self.assertEqual(row["raw"]["errors"], 4)
        self.assertEqual(row["normalized"]["errors"], 0)
        self.assertEqual(ev.normalized("I'm going-to Côte d’Azur!"), ["i'm", "going", "to", "côte", "d'azur"])
        self.assertEqual(ev.score("six", "6")["normalized"]["errors"], 1)

    def test_repeats_empty_output_and_more_than_100_percent(self):
        self.assertEqual(ev.score("we we go", "we go")["raw"]["errors"], 1)
        self.assertEqual(ev.score("we go", "")["normalized"]["wer_pct"], 100)
        self.assertEqual(ev.score("we", "we go home")["raw"]["wer_pct"], 200)
        self.assertEqual(ev.distance("a b c".split(), "a d b c x".split()), 2)
        self.assertEqual(ev.distance(["x", "y"], ["a", "b"]), 2)


class LocalFiles(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "audio").mkdir()
        sf.write(self.root / "audio/a.wav", np.zeros(8000), 8000)
        sf.write(self.root / "audio/b.flac", np.zeros((3 * 44100, 2)), 44100)
        self.a = {"id": "a", "audio": "audio/a.wav", "text": "JUMP.", "speaker": None, "split": "dev"}
        self.b = {"id": "b", "audio": "audio/b.flac", "text": "One two three"}

    def manifest(self, filename, *rows):
        path = self.root / filename
        data = "\n".join(map(json.dumps, rows))
        path.write_text("\n" + data + "\n", encoding="utf-8-sig")
        return path

    def run_local(self, files, responses):
        self.opened = []
        self.closed = False
        self.calls = []
        parent = self

        class StandIn:
            def __init__(self, runtime):
                parent.opened.append(runtime)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                parent.closed = True

            def __call__(self, audio):
                parent.calls.append(audio)
                reply = responses[len(parent.calls) - 1]
                if isinstance(reply, Exception):
                    raise reply
                return reply

        clock = iter([0.0, 1.5, 2.0, 2.25, 5.0, 5.5])
        return ev.evaluate(files, self.root, factory=StandIn, clock=clock.__next__)

    def test_two_manifests_one_model_word_weighting_and_file_time(self):
        files = [self.manifest("fast.jsonl", self.a), self.manifest("slow.jsonl", self.b)]
        result = self.run_local(files, ["jump", "One three"])
        self.assertEqual(self.opened, [self.root])
        self.assertTrue(self.closed)
        self.assertEqual(self.calls, [(self.root / r["audio"]).resolve() for r in [self.a, self.b]])
        self.assertEqual(result["startup_s"], 1.5)
        total = result["summary"]
        self.assertEqual(total["raw"]["wer_pct"], 50)
        self.assertEqual(total["normalized"]["wer_pct"], 25)
        self.assertEqual(total["audio_s"], 4)
        self.assertEqual(total["transcribe_s"], 0.75)
        self.assertAlmostEqual(total["rtfx"], 4 / 0.75)
        self.assertAlmostEqual(total["warm_rtfx"], 6)

    def test_errors_cannot_cancel_between_clips(self):
        dataset = self.manifest("dev.jsonl", dict(self.a, text="x y"), dict(self.b, text="z"))
        result = self.run_local([dataset], ["x", "y z"])
        self.assertEqual(result["summary"]["normalized"]["errors"], 2)

    def test_invalid_metadata_rejected_before_loading(self):
        cases = [[], [None], [{}], [dict(self.a, id=3)], [dict(self.a, text="")],
                 [dict(self.a, text="!?!")], [dict(self.a, audio="missing.wav")],
                 [self.a, dict(self.b, id="a")], [self.a, dict(self.a, id="b")]]
        for rows in cases:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.run_local([self.manifest("bad.jsonl", *rows)], [])
            self.assertFalse(self.opened)
        for raw in ['{"id":', '{"id":"1","id":"2","audio":"audio/a.wav","text":"go"}']:
            path = self.root / "bad.jsonl"
            path.write_text(raw, encoding="utf8")
            with self.assertRaisesRegex(ValueError, "line 1"):
                self.run_local([path], [])

    def test_cross_manifest_duplicate_and_confined_paths(self):
        a = self.manifest("a.jsonl", self.a)
        b = self.manifest("b.jsonl", self.a)
        with self.assertRaisesRegex(ValueError, "Repeated audio"):
            self.run_local([a, b], [])
        self.assertFalse(self.opened)
        for name in ("../a.wav", "https://example.test/x.wav", "/a.wav", "C:/a.wav", "x\\y.wav"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "relative paths"):
                self.run_local([self.manifest("test.jsonl", dict(self.a, audio=name))], [])

    def test_invalid_audio_rejected_before_inference(self):
        malformed = self.root / "bad.wav"
        self.manifest("test.jsonl", dict(self.a, audio="bad.wav"))
        for samples in [None, np.empty(0), np.zeros((8, 3)), np.array([np.nan])]:
            if samples is None:
                malformed.write_bytes(b"invalid")
            else:
                sf.write(malformed, samples, 16000, subtype="FLOAT")
            with self.assertRaisesRegex(ValueError, "line 2"):
                self.run_local([self.root / "test.jsonl"], [])
            self.assertFalse(self.opened)

    def test_cleanup_on_decoder_failure(self):
        with self.assertRaisesRegex(RuntimeError, "dev.jsonl clip a"):
            self.run_local([self.manifest("dev.jsonl", self.a)], [RuntimeError("failed")])
        self.assertTrue(self.closed)

    def test_cli_report_and_no_overwrite(self):
        dataset = self.manifest("dev.jsonl", self.a)
        dest = self.root / "report.json"
        args = [str(dataset), "--runtime", str(self.root), "--output", str(dest)]
        with patch.object(ev, "native") as constructor, patch.object(ev, "digest", return_value="sha"), \
                redirect_stdout(StringIO()) as output:
            constructor.return_value.__enter__.return_value.return_value = "private transcript"
            self.assertEqual(ev.main(args), 0)
            self.assertNotIn("private transcript", output.getvalue())
            self.assertNotIn("JUMP", output.getvalue())
            old = dest.read_bytes()
            data = json.loads(old)
            self.assertIsNone(data["summary"]["warm_rtfx"])
            self.assertEqual(data["runs"][0]["rows"][0]["transcript"], "private transcript")
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                ev.main(args)
            self.assertEqual(dest.read_bytes(), old)
            constructor.assert_called_once()


if __name__ == "__main__":
    unittest.main()
