"""Kit checks do not download weights or need a GPU."""
import unittest
from unittest.mock import patch

from benchmarks.protocol import ROOT, read
from . import run
from .package import SOURCES


class KitTest(unittest.TestCase):
    def test_release_inputs(self):
        for item in SOURCES:
            self.assertTrue((ROOT / item).is_file(), item)
        self.assertEqual(len(SOURCES), len(set(SOURCES)))
        self.assertFalse(any(p.endswith((".bin", ".env", ".zip")) for p in SOURCES))
        for name in ("Run benchmark.cmd", "Read me.txt"):
            (ROOT / "quickcheck" / name).read_text(encoding="ascii")

    @patch("quickcheck.run.sys.platform", "win32")
    @patch("quickcheck.run.platform.machine", return_value="AMD64")
    @patch("quickcheck.run.subprocess.check_output")
    def test_cpu_needs_no_driver_and_gpu_fails_early(self, query, machine):
        run.preflight("cpu")
        query.assert_not_called()
        query.return_value = "8.9\n"
        with self.assertRaisesRegex(ValueError, "Choose 1"):
            run.preflight("cuda")
        query.return_value = "12.0\n"
        run.preflight("compare")
        query.side_effect = FileNotFoundError
        with self.assertRaisesRegex(ValueError, "NVIDIA"):
            run.preflight("cuda")

    def test_separate_one_pass_from_two(self):
        report = read(ROOT / "benchmarks/performance.json")
        text = run.explain(report)
        self.assertEqual(text.count("WER "), 6)
        self.assertLess(text.index("two passes"), text.index("one pass"))
        for row in [*report["models"], report["same_session_recheck"]]:
            self.assertIn(f"{row['rtfx']:.2f}x real time", text)
        del report["same_session_recheck"]
        report["models"] = report["models"][:1]
        text = run.explain(report)
        self.assertEqual(text.count("WER "), 1)
        self.assertNotIn("one pass", text)
