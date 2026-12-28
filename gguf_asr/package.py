"""Build a small, explicitly enumerated source kit with Linux x86-64 CPU libraries."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def files():
    yield from ("LICENSE", "licenses/Apache-2.0.txt", "runtime/NOTICES.txt")
    for f in ("generate.py", "adapter.c", "pico_scribe.h", "simd.h", "nnapi.h"):
        yield "sdk/" + f
    for f in ("core.c", "weights.h", "expand.h", "native.json", "vocab.json"):
        yield "runtime/portable/source/" + f
    for f in ("__init__.py", "metrics.py", "protocol.py", "utterances.csv"):
        yield "benchmarks/" + f
    for f in (
        "__init__.py",
        "__main__.py",
        "convert.py",
        "nano.py",
        "large.py",
        "matrix.py",
        "vnni.cpp",
        "bench.py",
        "report.py",
        "package.py",
        "test_nano.py",
        "test_large.py",
        "cpu.json",
        "NOTICE.txt",
        "requirements.txt",
        "README.md",
    ):
        yield "gguf_asr/" + f
    yield "dist/gguf/libpico_gguf.so"
    yield "dist/gguf/liblarge.so"


def package(dest):
    manifest = {}
    with zipfile.ZipFile(dest, "x", zipfile.ZIP_DEFLATED) as z:
        for name in files():
            file = ROOT / name
            if file.is_symlink() or not file.is_file():
                raise ValueError(name)
            data = file.read_bytes()
            if name != "gguf_asr/package.py" and any(
                term in data
                for term in (
                    b"/home/",
                    b"C:" + bytes([92]) + b"Users",
                    b"BEGIN PRIVATE KEY",
                )
            ):
                raise ValueError(f"Review {name} before packaging")
            entry = zipfile.ZipInfo(name)
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED)
            manifest[name] = hashlib.sha256(data).hexdigest()
        z.writestr(
            zipfile.ZipInfo("CONTENTS.json"), json.dumps(manifest, indent=2) + "\n"
        )
    with zipfile.ZipFile(dest) as z:
        if z.testzip() is not None:
            raise ValueError("Archive integrity failure")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    package(p.parse_args().output)
