"""Verify the preview separately from the stable release. Python 3.11+, CPU only."""

import argparse
from math import isclose
from pathlib import Path
import re
from zipfile import BadZipFile

from benchmarks.compare import LOWER, SPLITS, accuracy_counts, count, number, validate_model, validated
from benchmarks.protocol import NATIVE, read, require
import setup_model
from verify_release import digest, inputs, verify_files

ROOT = Path(__file__).resolve().parent
PREVIEW = Path("benchmarks/preview")
RECORD = ROOT / PREVIEW / "evidence.json"
VERSION = "v1.1.0-preview.1"
REPORTS = ("accuracy.json", "timing.json", "performance.json", "browser.json", "checks.json")
DOCS = ("README.md", "CHANGELOG.md", "MODEL_CARD.md", "runtime/bundle.py")

# v1.0.1 carried forward the original v1.0.0 measurements. Keep the stable
# verifier and evidence intact even when recording a fresh preview.
BASELINE = {
    "verify_release.py": "48f31034bb412ca53e4077de055ed248cc1925ab8277e1ca895531dce26839d0",
    "benchmarks/evidence.json": "c29d7a17ae28dc3d7fee2280886994f2d2ac676801776d934bde6d81cdf42d62",
    "benchmarks/accuracy.json": "2ac40cd5a01c766ae360320806bb0d0f4daa43b4d702aff6dc51364e195e013b",
    "benchmarks/performance.json": "ce7b2fcbcac92c7a54e01453635963fca845042f18e51bcbcdeaad74ab2aaa32",
    "benchmarks/replication.json": "a93f8465a23bca6443b56d4dc332f4057b9b2336ee6239d32aa99d96227d1a74",
}

# Anchor the model and ranking index to the pair used for the preview runs.
CHECKPOINT = {
    "Nano.bin": (312306176, "73941882c863079f08654ec5cdd3a92f7ec281b08e2574b0b23de0189dfa725b"),
    "ranker.bin": (16564510, "c2d62a33f4e04c798ae5b735c56e6a718c7ef121085fc0da4bd42089c47beb64"),
}

# The CPU runs measured Nano.html, whose worker is embedded in the Studio ZIP.
STABLE_MODEL = "e04e5a620a9a0221a4cc705612fee4c48c8a457712b6fafc17f7c75d85d5abd9"
BROWSER_PAGES = [
    "dd0176ec3d5ec8e0aae487d5a3a66523ed44257c17aac4e98aea096d1195472e",
    "56fd213b7e07ca88df89f77e3c523c2237d3492ac4c7143640b1891ab0638071",
]
BROWSER_PANELS = {"one_core": [18], "two_cores": [18, 19]}


def manifest():
    release = read(ROOT / "release.json")
    require(release.keys() == {"version", "files"} and
            release["version"] == setup_model.VERSION == VERSION, "Wrong preview version")
    files = release["files"]
    require(files.keys() == {*CHECKPOINT, "Pico-Scribe.zip"}, "Unexpected release files")
    sums = []
    for name, row in files.items():
        require(row.keys() == {"bytes", "sha256"} and count(row, "bytes") > 0 and
                re.fullmatch("[0-9a-f]{64}", row["sha256"]), f"Invalid manifest entry: {name}")
        if name in CHECKPOINT:
            require((row["bytes"], row["sha256"]) == CHECKPOINT[name],
                    f"Different checkpoint: {name}")
        sums.append(f"{row['sha256']}  {name}")
    require(sums == (ROOT / "SHA256SUMS").read_text("utf8").splitlines(), "Bad SHA256SUMS")
    require(release == setup_model.MANIFEST, "Installer manifest mismatch")
    for name in DOCS:
        require(re.search(rf"\b{re.escape(VERSION)}(?![\w-]|\.\w)", (ROOT / name).read_text("utf8")),
                f"Version missing in {name}")
    return files


def accuracy_losses(stable, latest):
    """Compare edit counts on each full split, including losses hidden by rounding."""
    before, after = accuracy_counts(stable), accuracy_counts(latest)
    losses = []
    for split in SPLITS:
        old, new = stable[split], latest[split]
        require(old[NATIVE].keys() == new[NATIVE].keys(), f"{split}: unexpected score fields")
        for key in ("stock-nano", "cohere-2"):
            require(old[key] == new[key], f"{split}: changed reference {key}")
        if after[split, NATIVE] > before[split, NATIVE]:
            losses.append(split)
    return losses


def timing_losses(report, published, files):
    """Use the matched four-pass rerun, not the original two-pass throughput."""
    require(report.keys() == {"stable", "latest"}, "Expected stable and latest timings")
    old, new = report["stable"], report["latest"]
    for row in (old, new):
        validate_model(row, NATIVE, 4)
    require(old.keys() == published.keys() and new.keys() - {"changed"} == old.keys(),
            "Unexpected timing fields")
    if "changed" in new:
        require(count(new, "changed") <= 256, "Invalid changed transcript count")
    for key in ("weights_bytes", "ranker_bytes", "timing_panel_word_errors"):
        require(old[key] == published[key], f"Stable replay differs from published {key}")
    for key, name in (("weights_bytes", "Nano.bin"), ("ranker_bytes", "ranker.bin")):
        require(new[key] == files[name]["bytes"], f"Preview size mismatch: {name}")
    losses = [key for key in LOWER if new[key] > old[key]]
    if new["rtfx"] < old["rtfx"]:
        losses.append("rtfx")
    return losses


def verify_performance(report, published, latest):
    """Check the independent five-engine run against the matched preview replay."""
    require(report["version"] == VERSION, "Wrong five-engine report version")
    rows = validated(report)
    for name, row in rows.items():
        expected = latest if row["id"] == NATIVE else published[name]
        for key in ("weights_bytes", "ranker_bytes"):
            require(row[key] == expected[key], f"{name}: different {key} in five-engine report")
    require(rows[NATIVE]["timing_panel_word_errors"] == latest["timing_panel_word_errors"],
            "Different native word errors in five-engine report")


def verify_browser_row(row):
    """Check the fixed 24-clip CPU panel and recompute rates from the raw totals."""
    require(count(row, "count") == 24 and count(row, "words") == 506 and
            number(row, "audio_s") == 192.8659375, "Changed browser panel")
    require(0 < number(row, "median_s") <= number(row, "inference_s") <= number(row, "wall_s"),
            "Invalid browser times")
    require(number(row, "warm_rtfx") > 0, "Invalid warm throughput")
    for key, expected in (
        ("rtfx", row["audio_s"] / row["inference_s"]),
        ("wall_rtfx", row["audio_s"] / row["wall_s"]),
        ("wer_pct", 100 * count(row, "errors") / row["words"]),
    ):
        require(isclose(number(row, key), expected, rel_tol=1e-12), f"Inconsistent browser {key}")


def browser_losses(report, files):
    require(report.keys() == {"order", *BROWSER_PANELS} and report["order"] == ["stable", "latest"],
            "Unexpected browser panels or model order")
    results = {}
    for name, cpus in BROWSER_PANELS.items():
        panel = report[name]
        require(panel["cpus"] == cpus and panel["version"] == report["two_cores"]["version"] and
                re.fullmatch(r"\d+(?:\.\d+){3}", panel["version"]), f"Changed {name} browser setup")
        require(panel["model"] == [STABLE_MODEL, files["Nano.bin"]["sha256"]] and
                panel["page"] == BROWSER_PAGES, f"Changed {name} browser model or page")
        require(count(panel, "changed") <= 24, "Invalid changed transcript count")
        old, new = panel["summary"]
        verify_browser_row(old)
        verify_browser_row(new)
        peaks = panel["peak"]
        require(isinstance(peaks, list) and len(peaks) == 2 and
                all(type(p) is int and p > 0 for p in peaks), "Invalid browser peak bytes")
        losses = [key for key in ("errors", "median_s") if new[key] > old[key]]
        losses.extend(key for key in ("rtfx", "wall_rtfx", "warm_rtfx") if new[key] < old[key])
        if peaks[1] > peaks[0]:
            losses.append("peak_renderer_bytes")
        results[f"browser_{name}"] = losses
    return results


def evidence():
    """Return the reviewed record as a JSON-ready object. Never write or update it."""
    for name, expected in BASELINE.items():
        require(digest(ROOT / name) == expected, f"Changed v1.0.1 baseline: {name}")
    files = manifest()
    bench, preview = ROOT / "benchmarks", ROOT / PREVIEW
    extra = {p.name for p in preview.glob("*.json")} - set(REPORTS) - {RECORD.name}
    require(not extra, f"Untracked preview reports: {sorted(extra)}")
    published = validated(read(bench / "performance.json"))
    timing = read(preview / "timing.json")
    losses = {
        "accuracy": accuracy_losses(read(bench / "accuracy.json"), read(preview / "accuracy.json")),
        "timing": timing_losses(timing, published[NATIVE], files),
        **browser_losses(read(preview / "browser.json"), files),
    }
    verify_performance(read(preview / "performance.json"), published, timing["latest"])
    return {
        "version": VERSION,
        "baseline_version": "v1.0.1",
        "baseline_sha256": BASELINE.copy(),
        "inputs_sha256": inputs(ROOT),
        "reports_sha256": {name: digest(preview / name) for name in REPORTS},
        "regressions": losses,
    }


def check(*, assets=False, promotion=False):
    record = evidence()
    require(read(RECORD) == record, "Preview inputs, results or regression list differ from evidence")
    if assets:
        verify_files()
    losses = record["regressions"]
    if promotion:
        triggers = [f"{category}.{key}" for category, fields in losses.items() for key in fields]
        require(not triggers, "Promotion blocked by regressions: " + ", ".join(triggers))
    return losses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", action="store_true", help="Also verify local model, ranker and ZIP")
    parser.add_argument("--promotion", action="store_true", help="Reject any ASR, CUDA or browser regression")
    args = parser.parse_args()
    try:
        losses = check(assets=args.assets, promotion=args.promotion)
    except (ValueError, KeyError, TypeError, OSError, BadZipFile) as error:
        raise SystemExit(str(error)) from error
    print("Verified", VERSION, "evidence" + (" and assets" if args.assets else ""))
    for category, fields in losses.items():
        if fields:
            print(f"Known {category} regressions: {', '.join(fields)}")


if __name__ == "__main__":
    main()
