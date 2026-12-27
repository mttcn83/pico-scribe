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


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inputs():
    """Bind results to inference code, assets, scoring code and model checksums."""
    files = [ROOT / "release.json", BENCH / "utterances.csv"]
    for directory in (RUNTIME, BENCH):
        for path in directory.rglob("*"):
            if "tests" in path.parts or "__pycache__" in path.parts:
                continue
            if directory == BENCH and path.suffix != ".py":
                continue
            if path.suffix in {".py", ".cu", ".cubin", ".json", ".wasm", ".js",
                               ".c", ".h", ".npy", ".jinja"} or path.name == "requirements.txt":
                files.append(path)
    items = [(p.relative_to(ROOT).as_posix(), digest(p)) for p in files]
    return hashlib.sha256(json.dumps(sorted(items)).encode()).hexdigest()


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
    require(report["version"] == version, "Benchmark version mismatch")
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
