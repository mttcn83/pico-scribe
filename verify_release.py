"""Check release provenance without a GPU. Python 3.11+, standard library."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

from benchmarks.compare import accuracy_counts, compare, validated
from benchmarks.protocol import require
import setup_model

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "runtime"
BENCH = ROOT / "benchmarks"
RECORD = BENCH / "evidence.json"

# Only this Studio patch carries forward the original, byte-identical reports.
# These files still participate in the full per-release inputs() check.
STUDIO_PATCH = "v1.0.1"
MEASURED_RELEASE = "v1.0.0"
STUDIO_FILES = {
    "runtime/build_studio.py",
    "runtime/bundle.py",
    "runtime/portable/source/worker.js",
    "runtime/studio/app.js",
    "runtime/studio/metrics.js",
    "runtime/studio/portable.js",
    "runtime/studio_server.py",
}
# From measured_inputs() and benchmarks/evidence.json in the v1.0.0 source tag.
MEASURED_INPUTS = "1ecc0fa040f8c7de2f4304a4be1530bc106d288b5972eadf149f223542afa72a"
MEASURED_EVIDENCE = "0d2699de351bf16e289f092c4fd910ac9a5fd4f352c0900a92817f3c5c9b21f5"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def input_files(root):
    bench = root / "benchmarks"
    files = [root / "release.json", bench / "utterances.csv"]
    for directory in (root / "runtime", bench):
        for path in directory.rglob("*"):
            if "tests" in path.parts or "__pycache__" in path.parts:
                continue
            if directory == bench and path.suffix != ".py":
                continue
            if path.suffix in {".py", ".cu", ".cubin", ".json", ".wasm", ".js",
                               ".c", ".h", ".npy", ".jinja"} or path.name == "requirements.txt":
                files.append(path)
    return [(p.relative_to(root).as_posix(), digest(p)) for p in files]


def fingerprint(items):
    return hashlib.sha256(json.dumps(sorted(items)).encode()).hexdigest()


def inputs(root=ROOT):
    """Bind results to inference code, assets, scoring code and model checksums."""
    return fingerprint(input_files(root))


def measured_inputs(root):
    """Pin the v1.0.0 model, both engines, benchmark inputs and original reports."""
    assets = read(root / "release.json")["files"]
    items = [
        (name, sha) for name, sha in input_files(root)
        if name != "release.json" and name not in STUDIO_FILES
    ]
    for name in ("Nano.bin", "ranker.bin"):
        items.append((name, assets[name]))
    for name in ("requirements.txt", "performance.json", "accuracy.json", "replication.json"):
        items.append(("benchmarks/" + name, digest(root / "benchmarks" / name)))
    return fingerprint(items)


def verify_studio_patch(previous):
    require(measured_inputs(ROOT) == MEASURED_INPUTS,
            "The v1.0.1 Studio patch must preserve the v1.0.0 checkpoint, engines and measurements")
    if previous:
        base = previous.resolve()
        release = read(base.parent / "release.json")
        require(release["version"] == MEASURED_RELEASE,
                "Use the original v1.0.0 source checkout for --previous")
        require(measured_inputs(base.parent) == MEASURED_INPUTS, "Changed v1.0.0 baseline")
        require(digest(base / "evidence.json") == MEASURED_EVIDENCE, "Changed v1.0.0 evidence")
        require(read(base / "evidence.json") == {
            "version": MEASURED_RELEASE,
            "inputs_sha256": inputs(base.parent),
            "performance_sha256": digest(base / "performance.json"),
            "accuracy_sha256": digest(base / "accuracy.json"),
        }, "Unverified v1.0.0 evidence")


def verify_files():
    from runtime.bundle import contents

    files = contents()

    for name, expected in setup_model.MANIFEST["files"].items():
        path = files[name] if name in files else RUNTIME / name
        require(setup_model.matches(path, expected), f"Bad asset: {name}")
    with ZipFile(RUNTIME / "Pico-Scribe.zip") as archive:
        require(archive.namelist() == list(files), "Unexpected ZIP contents")
        for name, path in files.items():
            with archive.open(name) as stream:
                value = hashlib.file_digest(stream, "sha256").hexdigest()
            require(value == digest(path), f"ZIP differs from source: {name}")


def read(path):
    return json.loads(path.read_bytes())


def check(args):
    version = setup_model.VERSION
    require(re.fullmatch(r"v\d+\.\d+\.\d+", version), "Bad version")
    for name in ("CHANGELOG.md", "MODEL_CARD.md", "runtime/bundle.py", "site/index.html"):
        require(version in (ROOT / name).read_text("utf8"), f"Version missing in {name}")
    assets = setup_model.MANIFEST["files"]
    expected = [f"{row['sha256']}  {name}" for name, row in assets.items()]
    require(expected == (ROOT / "SHA256SUMS").read_text().splitlines(), "Bad SHA256SUMS")
    perf, accuracy = BENCH / "performance.json", BENCH / "accuracy.json"
    report, scores = read(perf), read(accuracy)
    native = validated(report)["pico-scribe"]
    accuracy_counts(scores)
    measured = MEASURED_RELEASE if version == STUDIO_PATCH else version
    require(report["version"] == measured, "Benchmark version mismatch")
    if version == STUDIO_PATCH:
        verify_studio_patch(args.previous)
    for key, file in (("weights_bytes", "Nano.bin"), ("ranker_bytes", "ranker.bin")):
        require(native[key] == assets[file]["bytes"], f"Wrong benchmark size: {file}")
    if args.previous:
        broken = compare(read(args.previous / perf.name), report,
                         read(args.previous / accuracy.name), scores)
        require(not broken, "\n".join(broken))
    if args.assets or args.record:
        verify_files()
    record = {"version": version, "inputs_sha256": inputs(),
              "performance_sha256": digest(perf), "accuracy_sha256": digest(accuracy)}
    if version == STUDIO_PATCH:
        record.update(benchmark_version=measured, measured_inputs_sha256=MEASURED_INPUTS)
    if args.record:
        require(args.previous or version == "v1.0.0", "Pass --previous for a new release")
        RECORD.write_text(json.dumps(record, indent=2) + "\n", encoding="utf8", newline="\n")
    require(read(RECORD) == record, "Inference or benchmark files changed. Rerun and review measurements.")
    print("Verified", version, "release evidence" + (" and assets" if args.assets or args.record else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", action="store_true", help="Also check local model, ranker and ZIP")
    parser.add_argument("--previous", type=Path, help="Benchmark directory of the preceding release")
    parser.add_argument("--record", action="store_true", help="Bind reviewed results to this release")
    try:
        check(parser.parse_args())
    except (ValueError, KeyError, TypeError, OSError) as error:
        raise SystemExit(str(error)) from error
