import copy
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from benchmarks.compare import compare, validated
from benchmarks.metrics import FRAMES, RATE, WORDS, aggregate, latency, normalized
from benchmarks.protocol import HERE, MANIFEST, NATIVE, ROOT, manifest, read


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.base = read(HERE / "performance.json")
        self.trial = copy.deepcopy(self.base)
        self.accuracy = read(HERE / "accuracy.json")

    def invalid(self, trial):
        with self.assertRaises((ValueError, KeyError, TypeError)):
            compare(self.base, trial)

    def test_public_measurements(self):
        self.assertEqual(
            compare(self.base, self.trial, self.accuracy, self.accuracy), []
        )
        self.assertEqual(len(self.base["models"]), 5)
        self.assertEqual(self.base["same_session_recheck"]["calls"], 256)

    def test_replication_preserves_edits_and_model_sizes(self):
        """The two published sessions differ in timing but used the same models."""
        first = validated(self.base)
        repeat = validated(read(HERE / "replication.json"))
        self.assertEqual(first.keys(), repeat.keys())
        for name, original in first.items():
            for field in ("timing_panel_words", "timing_panel_word_errors",
                          "weights_bytes", "ranker_bytes"):
                with self.subTest(engine=name, field=field):
                    self.assertEqual(original[field], repeat[name][field])

    def test_public_order_and_denominator(self):
        rows = manifest()
        self.assertEqual(rows[0]["panel"], "warmup")
        self.assertEqual(len(rows), 257)
        self.assertEqual(len({r["id"].split("-")[0] for r in rows[1:]}), 71)
        self.assertEqual(sum(r["frames"] for r in rows[1:]), FRAMES)
        self.assertEqual(normalized("It's $6, OK?"), "it's 6 ok")

    def test_latency_uses_total_seconds_and_linear_percentiles(self):
        measured = latency([0.001, 0.002, 0.003, 0.01], 0.2)
        self.assertEqual(measured["rtfx"], 12.5)
        self.assertEqual(measured["rtf"], 0.08)
        self.assertEqual(measured["latency_mean_ms"], 4.0)
        self.assertEqual(measured["latency_p50_ms"], 2.5)
        self.assertEqual(measured["latency_p95_ms"], 8.95)
        for times in ([], [0, 1], [math.nan, 0.05], [-1, 2]):
            with self.assertRaises(ValueError):
                latency(times, 2)

    def test_quality_loss_even_when_resources_improve(self):
        for row in (self.trial["models"][0], self.trial["same_session_recheck"]):
            row["timing_panel_word_errors"] += 1
            row["timing_panel_wer_pct"] = round(
                100 * row["timing_panel_word_errors"] / WORDS, 3
            )
            row["peak_vram_mb"] -= 10
        problems = compare(self.base, self.trial)
        self.assertTrue(any("timing_panel_word_errors" in s for s in problems))

    def test_time_loss_with_consistent_reciprocals(self):
        row = self.trial["models"][0]
        row.update(latency([0.08] * 512, 2 * FRAMES / RATE))
        problems = compare(self.base, self.trial)
        for field in (
            "rtfx",
            "rtf",
            "latency_mean_ms",
            "latency_p50_ms",
            "latency_p95_ms",
        ):
            self.assertTrue(any(field in s for s in problems))

    def test_memory_tail_and_storage_regressions(self):
        for key in ("peak_ram_mb", "peak_vram_mb", "latency_p95_ms", "weights_bytes"):
            with self.subTest(key=key):
                trial = copy.deepcopy(self.base)
                trial["models"][1][key] += 1
                self.assertTrue(any(key in s for s in compare(self.base, trial)))
        self.trial["same_session_recheck"]["peak_ram_mb"] += 1
        self.assertTrue(
            any("same_session_recheck" in s for s in compare(self.base, self.trial))
        )

    def test_better_result_passes_and_model_order_does_not_matter(self):
        self.trial["models"][0]["peak_vram_mb"] -= 1
        self.trial["models"].reverse()
        self.assertEqual(compare(self.base, self.trial), [])

    def test_missing_mismatched_and_nonfinite(self):
        for key, value in (
            ("protocol", "other"),
            ("runtime", "other"),
            ("hardware", "other"),
            ("manifest_sha256", "0" * 64),
            ("batch_size", 2),
            ("unique_recordings", 257),
            ("gpu_samples_per_panel", 129),
            ("reference_revisions", {}),
        ):
            with self.subTest(key=key):
                self.invalid({**self.base, key: value})
        for key, value in (
            ("peak_ram_mb", math.nan),
            ("peak_vram_mb", math.inf),
            ("latency_p50_ms", -1),
            ("passes", True),
            ("calls", 256),
            ("timed_seconds", 0),
            ("timing_panel_words", 5000),
            ("timing_panel_word_errors", -1),
            ("timing_panel_wer_pct", 0),
            ("rtfx", 1e6),
            ("rtf", 0.1),
            ("ranker_bytes", 0),
        ):
            with self.subTest(key=key):
                trial = copy.deepcopy(self.base)
                trial["models"][0][key] = value
                self.invalid(trial)
        for key in ("same_session_recheck", "models", "version"):
            trial = copy.deepcopy(self.base)
            del trial[key]
            self.invalid(trial)
        self.invalid({**self.base, "models": self.base["models"][:-1]})
        self.trial["models"][0] = self.trial["models"][1]
        self.invalid(self.trial)

    def test_seven_split_coverage_and_loss(self):
        trial = copy.deepcopy(self.accuracy)
        record = trial["earnings22_cleaned_aa_chunked"][NATIVE]
        for field in ("errors", "total", "sub"):
            record[field] += 1
        record["err_rate"] = record["errors"] / record["words"]
        record["wer_pct"] = 100 * record["err_rate"]
        record["wer"] = round(record["wer_pct"], 2)
        problems = compare(self.base, self.trial, self.accuracy, trial)
        self.assertTrue(any("earnings22" in s for s in problems))
        record["scoring_units"] = 341
        with self.assertRaises(ValueError):
            compare(self.base, self.trial, self.accuracy, trial)
        del trial["earnings22_cleaned_aa_chunked"]
        with self.assertRaises(ValueError):
            compare(self.base, self.trial, self.accuracy, trial)

    def test_panel_repeats_must_match(self):
        groups = []
        for n in (1, 2):
            for panel, words in (("A", 2444), ("B", 2521)):
                calls = [
                    {"id": r["id"], "time": 0.01, "transcript_sha256": "0" * 64}
                    for r in manifest()
                    if r["panel"] == panel
                ]
                groups.append(
                    {
                        "id": NATIVE,
                        "panel": panel,
                        "pass": n,
                        "manifest_sha256": MANIFEST,
                        "calls": calls,
                        "words": words,
                        "errors": 1,
                        "ram_bytes": 100000000,
                        "vram_bytes": 200000000,
                        "gpu_samples": 130,
                    }
                )

        def summarize():
            return aggregate(NATIVE, groups, (300000000, 18000000), 2)

        result = summarize()
        self.assertEqual(result["timing_panel_word_errors"], 2)
        self.assertEqual(result["calls"], 512)
        groups[-1]["calls"][0]["transcript_sha256"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "Repeated outputs"):
            summarize()
        groups[-1]["calls"].pop()
        with self.assertRaisesRegex(ValueError, "reordered"):
            summarize()

    def test_cli_exit_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trial.json"
            cmd = [
                sys.executable,
                "-B",
                "-m",
                "benchmarks",
                "compare",
                str(HERE / "performance.json"),
                str(path),
            ]

            def run(text):
                path.write_text(text, encoding="utf8")
                return subprocess.run(
                    cmd, cwd=ROOT, capture_output=True, text=True, check=False
                )

            self.assertEqual(run(json.dumps(self.base)).returncode, 0)
            self.trial["models"][-1]["peak_ram_mb"] += 1
            result = run(json.dumps(self.trial))
            self.assertEqual(result.returncode, 1)
            self.assertIn("regressed", result.stderr)
            for text in ('{"x":1,"x":2}', "{}", "[]", "null", "bad data"):
                self.assertNotEqual(run(text).returncode, 0)
