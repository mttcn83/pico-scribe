"""Install verified model assets for Studio or the native SDK. Python 3.11+."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.request import Request, urlopen
import zipfile

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "runtime"
PORTABLE = RUNTIME / "portable"
VERSION = "v1.0.1"
MANIFEST = json.loads((ROOT / "release.json").read_bytes())
if MANIFEST["version"] != VERSION or set(MANIFEST["files"]) != {
    "Pico-Scribe.zip",
    "Nano.bin",
    "ranker.bin",
}:
    raise ValueError(f"Use the release.json supplied with Pico Scribe {VERSION}.")
BASE = f"https://github.com/mttcn83/pico-scribe/releases/download/{VERSION}/"


def matches(path, expected):
    if not path.is_file() or path.stat().st_size != expected["bytes"]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected["sha256"]


def copy_verified(source, target, expected):
    # Build beside the destination so promotion is atomic even on Windows.
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as out:
            tmp = Path(out.name)
            while data := source.read(1024 * 1024):
                if out.tell() + len(data) > expected["bytes"]:
                    raise ValueError(f"Unexpected length for {target.name}")
                out.write(data)
        if not matches(tmp, expected):
            raise ValueError(f"Checksum mismatch for {target.name}")
        tmp.replace(target)
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)


def get_asset(name, path, directory):
    expected = MANIFEST["files"][name]
    if directory:
        source = directory / name
        if not matches(source, expected):
            raise ValueError(f"Wrong release file: {source}")
        with source.open("rb") as stream:
            copy_verified(stream, path, expected)
        return
    print(f"Downloading {name} ({expected['bytes'] / 1e6:.1f} MB)", flush=True)
    req = Request(BASE + name, headers={"User-Agent": "pico-scribe-installer"})
    with urlopen(req, timeout=180) as response:
        copy_verified(response, path, expected)


def install_sdk(directory=None):
    """Install only the model consumed by the portable C library."""
    model = PORTABLE / "Nano.bin"
    expected = MANIFEST["files"][model.name]
    if model.is_symlink() or (model.exists() and not matches(model, expected)):
        raise FileExistsError(f"Move the existing file or link before installing: {model}")
    if not model.exists():
        get_asset(model.name, model, directory)
    print(f"Verified Pico Scribe {VERSION} SDK model:", model)


def install(directory=None, browser_only=False, *, build_studio=True):
    model = PORTABLE / "Nano.bin"
    ranking = RUNTIME / "ranker.bin"
    targets = [model] if browser_only else [model, ranking]
    for path in targets:
        if path.exists() and not matches(path, MANIFEST["files"][path.name]):
            raise FileExistsError(
                f"Keep a backup of the existing file and move it before installing: {path}"
            )
    if not model.exists():
        with tempfile.TemporaryDirectory() as temp:
            archive = Path(temp) / "Pico-Scribe.zip"
            get_asset(archive.name, archive, directory)
            with zipfile.ZipFile(archive) as z:
                expected = MANIFEST["files"][model.name]
                if (
                    z.namelist().count(model.name) != 1
                    or z.getinfo(model.name).file_size != expected["bytes"]
                ):
                    raise ValueError(
                        f"Expected one matching {model.name} in {archive.name}."
                    )
                with z.open(model.name) as stream:
                    copy_verified(stream, model, expected)
    if not browser_only and not ranking.exists():
        get_asset("ranker.bin", ranking, directory)
    if not build_studio:
        return
    for script in (PORTABLE / "source/build.py", RUNTIME / "build_studio.py"):
        subprocess.run([sys.executable, "-B", "-X", "utf8", script], check=True)
    if not browser_only:
        from pico_scribe.build import bindings
        bindings()
    print(f"Pico Scribe {VERSION} is ready. Open", PORTABLE / "Pico Scribe.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-dir", type=Path, help="Use local release files instead of GitHub."
    )
    target = parser.add_mutually_exclusive_group()
    target.add_argument(
        "--sdk-only", action="store_true", help="Fetch just Nano.bin for native apps."
    )
    target.add_argument(
        "--browser-only", action="store_true", help="Skip the CUDA-only ranking index."
    )
    args = parser.parse_args()
    if args.sdk_only:
        install_sdk(args.from_dir)
    else:
        install(args.from_dir, args.browser_only)
