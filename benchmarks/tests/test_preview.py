"""Exercise the preview gate in a temporary checkout with synthetic replay data."""

import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.metrics import FRAMES, RATE, WORDS, latency
from benchmarks.protocol import NATIVE, read
import verify_preview as preview


def write(path, data):
    path.write_text(json.dumps(data) + "\n", encoding="utf8")


def resize(row, key, size):
    row[key] = size
    row["model_data_mb"] = round((row["weights_bytes"] + row["ranker_bytes"]) / 1e6, 2)


def edit(row, delta):
    for key in ("errors", "total", "sub"):
        row[key] += delta
    row["err_rate"] = row["errors"] / row["words"]
    row["wer_pct"] = 100 * row["err_rate"]
    row["wer"] = round(row["wer_pct"], 2)


def browser_fixture():
    audio = 192.8659375
    row = {
        "count": 24, "words": 506, "errors": 20, "wer_pct": 100 * 20 / 506,
        "audio_s": audio, "inference_s": 96, "median_s": 4, "wall_s": 100,
        "rtfx": audio / 96, "warm_rtfx": 2.1, "wall_rtfx": audio / 100,
    }
    report = {"order": ["stable", "latest"]}
    for name, cpus in preview.BROWSER_PANELS.items():
        report[name] = {
            "version": "120.0.0.1", "cpus": cpus,
            "model": [preview.STABLE_MODEL, preview.CHECKPOINT["Nano.bin"][1]],
            "page": preview.BROWSER_PAGES, "changed": 0,
            "summary": [row.copy(), row.copy()], "peak": [250000000, 250000000],
        }
    return report


class PreviewTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.reports = self.root / preview.PREVIEW
        self.reports.mkdir(parents=True)
        (self.root / "runtime").mkdir()
        for name in (*preview.BASELINE, "release.json", "SHA256SUMS", "benchmarks/utterances.csv"):
            shutil.copyfile(preview.ROOT / name, self.root / name)
        for name in preview.DOCS:
            (self.root / name).write_text(preview.VERSION, encoding="utf8")
        self.enterContext(patch.object(preview, "ROOT", self.root))
        self.enterContext(patch.object(preview, "RECORD", self.reports / "evidence.json"))

        self.scores = read(self.root / "benchmarks/accuracy.json")
        self.performance = read(self.root / "benchmarks/performance.json")
        self.performance["version"] = preview.VERSION
        model = next(row for row in self.performance["models"] if row["id"] == NATIVE)
        stable = copy.deepcopy(model)
        stable["passes"] = 4
        stable.update(latency([0.04] * 1024, 4 * FRAMES / RATE))
        self.timing = {"stable": stable, "latest": {**stable, "changed": 2}}
        for row in (self.timing["latest"], model, self.performance["same_session_recheck"]):
            resize(row, "ranker_bytes", preview.CHECKPOINT["ranker.bin"][0])
        write(self.reports / "performance.json", self.performance)
        write(self.reports / "timing.json", self.timing)
        write(self.reports / "accuracy.json", self.scores)
        write(self.reports / "browser.json", browser_fixture())
        write(self.reports / "checks.json", {"tests": 2})

    def record(self):
        record = preview.evidence()
        write(preview.RECORD, record)
        return record

    def test_clean_preview_and_optional_local_assets(self):
        self.assertFalse(preview.RECORD.exists())
        record = self.record()
        self.assertEqual(set(record["reports_sha256"]), set(preview.REPORTS))
        with patch.object(preview, "verify_files") as verify:
            self.assertEqual(preview.check(promotion=True), {
                "accuracy": [], "timing": [], "browser_one_core": [], "browser_two_cores": []
            })
            verify.assert_not_called()
            preview.check(assets=True)
            verify.assert_called_once_with()

    def test_one_edit_blocks_even_if_rounded_wer_is_unchanged_and_total_improves(self):
        row = self.scores["spgispeech"][NATIVE]
        rounded = row["wer"]
        edit(row, 1)
        self.assertEqual(row["wer"], rounded)
        edit(self.scores["ami_cleaned"][NATIVE], -10)
        write(self.reports / "accuracy.json", self.scores)
        record = self.record()
        self.assertEqual(preview.check()["accuracy"], ["spgispeech"])
        with patch("sys.argv", ["verify_preview.py", "--promotion"]):
            with self.assertRaisesRegex(SystemExit, "Promotion blocked.*spgispeech"):
                preview.main()
        record["regressions"]["accuracy"].clear()
        write(preview.RECORD, record)
        with self.assertRaisesRegex(ValueError, "differ from evidence"):
            preview.check()

    def test_timing_loss_blocks_despite_lower_memory_and_smaller_ranker(self):
        row = self.timing["latest"]
        row.update(latency([0.041] * 1024, 4 * FRAMES / RATE))
        row["peak_ram_mb"] -= 10
        write(self.reports / "timing.json", self.timing)
        self.record()
        self.assertEqual(set(preview.check()["timing"]), {
            "timed_seconds", "rtf", "rtfx", "latency_mean_ms", "latency_p50_ms", "latency_p95_ms"
        })
        with self.assertRaisesRegex(ValueError, "Promotion blocked.*rtfx"):
            preview.check(promotion=True)

    def test_browser_peak_and_errors_each_block_promotion(self):
        report = browser_fixture()
        report["two_cores"]["peak"][1] += 1
        write(self.reports / "browser.json", report)
        self.record()
        self.assertEqual(preview.check()["browser_two_cores"], ["peak_renderer_bytes"])
        with self.assertRaisesRegex(ValueError, "browser_two_cores.peak_renderer_bytes"):
            preview.check(promotion=True)

        report = browser_fixture()
        row = report["one_core"]["summary"][1]
        row["errors"] += 1
        row["wer_pct"] = 100 * row["errors"] / row["words"]
        report["one_core"]["changed"] = 1
        write(self.reports / "browser.json", report)
        self.record()
        with self.assertRaisesRegex(ValueError, "browser_one_core.errors"):
            preview.check(promotion=True)

    def test_browser_speed_and_median_are_checked_within_panel(self):
        report = browser_fixture()
        row = report["one_core"]["summary"][1]
        row.update(inference_s=99, rtfx=row["audio_s"] / 99, median_s=4.1)
        write(self.reports / "browser.json", report)
        self.record()
        self.assertEqual(preview.check()["browser_one_core"], ["median_s", "rtfx"])
        with self.assertRaisesRegex(ValueError, "browser_one_core.rtfx"):
            preview.check(promotion=True)

    def test_browser_requires_correct_denominators_rates_and_models(self):
        path = self.reports / "browser.json"
        for field in ("words", "count", "audio_s", "rtfx", "wer_pct"):
            with self.subTest(field=field):
                report = browser_fixture()
                report["two_cores"]["summary"][0][field] += 1
                write(path, report)
                with self.assertRaises(ValueError):
                    preview.evidence()
        report = browser_fixture()
        report["one_core"]["model"].reverse()
        write(path, report)
        with self.assertRaisesRegex(ValueError, "browser model"):
            preview.evidence()

    def test_all_reports_and_inference_inputs_are_bound(self):
        self.record()
        for path in [self.reports / name for name in preview.REPORTS] + [self.root / "runtime/bundle.py"]:
            with self.subTest(file=path.name):
                original = path.read_bytes()
                path.write_bytes(original + b"\n")
                with self.assertRaisesRegex(ValueError, "differ from evidence"):
                    preview.check()
                path.write_bytes(original)

    def test_stable_reports_and_verifier_cannot_be_rerecorded(self):
        for name in preview.BASELINE:
            with self.subTest(name=name):
                path = self.root / name
                original = path.read_bytes()
                path.write_bytes(original + b"\n")
                with self.assertRaisesRegex(ValueError, "Changed v1.0.1 baseline"):
                    preview.evidence()
                path.write_bytes(original)

    def test_version_checksum_and_checkpoint(self):
        for name in preview.DOCS:
            with self.subTest(name=name):
                path = self.root / name
                path.write_text(preview.VERSION + "0", encoding="utf8")
                with self.assertRaisesRegex(ValueError, "Version missing"):
                    preview.evidence()
                path.write_text(preview.VERSION, encoding="utf8")
        (self.root / "SHA256SUMS").write_text("", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "Bad SHA256SUMS"):
            preview.evidence()
        release = read(self.root / "release.json")
        release["files"]["Nano.bin"]["sha256"] = "0" * 64
        write(self.root / "release.json", release)
        with self.assertRaisesRegex(ValueError, "Different checkpoint"):
            preview.evidence()

    def test_reject_incomplete_or_modified_comparisons(self):
        trial = copy.deepcopy(self.scores)
        del trial["ami_cleaned"]
        with self.assertRaisesRegex(ValueError, "Different Open ASR splits"):
            preview.accuracy_losses(self.scores, trial)
        trial = copy.deepcopy(self.scores)
        edit(trial["urgent2024"]["stock-nano"], 1)
        with self.assertRaisesRegex(ValueError, "changed reference"):
            preview.accuracy_losses(self.scores, trial)
        self.scores["urgent2024"][NATIVE]["extra"] = 1
        write(self.reports / "accuracy.json", self.scores)
        with self.assertRaisesRegex(ValueError, "unexpected score fields"):
            preview.evidence()

    def test_reject_bad_replay(self):
        for key, value in (("passes", 2), ("changed", 257), ("rtfx", 0.1), ("peak_ram_mb", -1)):
            with self.subTest(field=key):
                report = copy.deepcopy(self.timing)
                report["latest"][key] = value
                write(self.reports / "timing.json", report)
                with self.assertRaises(ValueError):
                    preview.evidence()

    def test_five_engine_report_must_match_preview(self):
        path = self.reports / "performance.json"
        write(path, {**self.performance, "version": "v1.0.1"})
        with self.assertRaisesRegex(ValueError, "Wrong five-engine report version"):
            preview.evidence()
        other = next(row for row in self.performance["models"] if row["id"] != NATIVE)
        size = other["weights_bytes"]
        resize(other, "weights_bytes", size + 1)
        write(path, self.performance)
        with self.assertRaisesRegex(ValueError, "different weights_bytes"):
            preview.evidence()
        resize(other, "weights_bytes", size)
        model = next(row for row in self.performance["models"] if row["id"] == NATIVE)
        for row in (model, self.performance["same_session_recheck"]):
            row["timing_panel_word_errors"] += 1
            row["timing_panel_wer_pct"] = round(100 * row["timing_panel_word_errors"] / WORDS, 3)
        write(path, self.performance)
        with self.assertRaisesRegex(ValueError, "Different native word errors"):
            preview.evidence()
