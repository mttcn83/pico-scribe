"""Build a Linux desktop release from a clean checkout with verified assets."""
import gzip
import hashlib
import platform
from pathlib import Path
import subprocess
import sys
import tarfile

import setup_model
from . import build

ROOT = setup_model.ROOT
NAME = "Pico-Scribe-Desktop-1.0.0-linux-x86_64"


def package():
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise RuntimeError("Build on x86-64 Linux")
    if Path.cwd() != ROOT:
        raise RuntimeError("Run from the project root")
    subprocess.run([sys.executable, "-B", "verify_release.py", "--assets"], check=True)
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"]):
        raise RuntimeError("Commit changes before building")
    build.bindings()
    library = build.build_cpu()
    tracked = subprocess.check_output([
        "git", "ls-files", "-z", "runtime", "sdk", "licenses", "pico_scribe",
        "setup_model.py", "release.json", "LICENSE", "SECURITY.md", "benchmarks/utterances.csv"
    ]).decode().split("\0")
    paths = {p: ROOT / p for p in tracked if p}
    paths["pico-scribe"] = paths.pop("pico_scribe/launch.sh")
    paths["README.md"] = paths["pico_scribe/README.md"]
    for item in (library, *(build.OUT / f"{m}.py" for m in ("device", "engine", "nano", "studio_server")),
                 setup_model.PORTABLE / "Nano.bin", setup_model.RUNTIME / "ranker.bin",
                 setup_model.PORTABLE / "Nano.html", setup_model.PORTABLE / "Pico Scribe.html"):
        paths[item.relative_to(ROOT).as_posix()] = item
    dest = ROOT / "dist" / (NAME + ".tar.gz")
    dest.parent.mkdir(exist_ok=True)
    with dest.open("wb") as stream, gzip.GzipFile(filename="", mode="wb", fileobj=stream,
            compresslevel=5, mtime=0) as raw, tarfile.open(mode="w|", fileobj=raw) as archive:
        for key, path in sorted(paths.items()):
            if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(ROOT):
                raise ValueError(key)
            entry = tarfile.TarInfo(NAME + "/" + key)
            entry.size = path.stat().st_size
            entry.mode = 0o755 if key == "pico-scribe" else 0o644
            with path.open("rb") as source:
                archive.addfile(entry, source)
    with dest.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    dest.with_suffix(".gz.sha256").write_text(f"{sha}  {dest.name}\n", encoding="ascii")
    print(dest.name, dest.stat().st_size, sha)


if __name__ == "__main__":
    package()
