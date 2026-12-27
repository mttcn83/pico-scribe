"""Create the offline reading studio distribution with a single weight file."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import zlib
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

VERSION = "v1.1.0-preview.1"
root = Path(__file__).resolve().parent
portable = root / "portable"
files = {
    "Pico Scribe.html": portable / "Pico Scribe.html",
    "Nano.bin": portable / "Nano.bin",
    "Readme.txt": portable / "Readme.txt",
    "NOTICES.txt": root / "NOTICES.txt",
    "LICENSE": root.parent / "LICENSE",
    "licenses/albert-sans-OFL.txt": root / "studio/albert-sans-OFL.txt",
    "licenses/newsreader-OFL.txt": root / "studio/newsreader-OFL.txt",
}


def write_entry(archive, name, path):
    """Use fixed entry metadata to keep builds independent of OS and checkout time."""
    info = ZipInfo(name)
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    info.file_size = path.stat().st_size
    info.compress_type = ZIP_DEFLATED
    with path.open("rb") as source, archive.open(info, "w") as target:
        # The stdlib has no public per-entry tuning hook. Use its normal
        # Deflate stream on implementations without CPython's compressor.
        if name == "Nano.bin" and isinstance(
            getattr(target, "_compressor", None), type(zlib.compressobj())
        ):
            target._compressor = zlib.compressobj(
                9, zlib.DEFLATED, -15, 9, zlib.Z_HUFFMAN_ONLY
            )
        while chunk := source.read(1048576):
            target.write(chunk)


def describe(path):
    with path.open("rb") as f:
        return dict(
            sha256=file_digest(f, "sha256").hexdigest(), bytes=path.stat().st_size
        )


def contents():
    entries = dict(files)
    for name in ("Pico Scribe.html", "Readme.txt"):
        if f"Pico Scribe {VERSION}" not in entries[name].read_text(encoding="utf8"):
            raise ValueError(f"Wrong release version in {name}")
    if f"version {VERSION[1:]}" not in entries["NOTICES.txt"].read_text(
        encoding="utf8"
    ):
        raise ValueError("Wrong release version in NOTICES.txt")
    directory = root.parent / "licenses"
    if not directory.is_dir():
        raise FileNotFoundError(
            "Include the project licenses directory before packaging."
        )
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        if path.is_symlink() or not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError(f"Unexpected license path: {path}")
        name = path.relative_to(root.parent).as_posix()
        if name in entries and describe(path) != describe(entries[name]):
            raise ValueError(f"Conflicting license texts: {name}")
        entries[name] = path
    for path in entries.values():
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Missing or empty release input: {path}")
    return entries


def build(update_release=False):
    entries = contents()
    target = root / "Pico-Scribe.zip"
    temp = target.with_suffix(".tmp.zip")
    try:
        with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=9) as z:
            for name, path in entries.items():
                write_entry(z, name, path)
        with ZipFile(temp) as z:
            if z.namelist() != list(entries):
                raise ValueError("Unexpected entries in archive")
            for name, path in entries.items():
                with z.open(name) as src, path.open("rb") as expected:
                    if (
                        file_digest(src, "sha256").digest()
                        != file_digest(expected, "sha256").digest()
                    ):
                        raise ValueError(f"Archive failed verification for {name}")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    print(target, target.stat().st_size)
    if update_release:
        manifest = root.parent / "release.json"
        assets = (target, root / "ranker.bin", portable / "Nano.bin")
        release = dict(
            version=VERSION, files={path.name: describe(path) for path in assets}
        )
        pending = manifest.with_suffix(".json.tmp")
        pending.write_text(
            json.dumps(release, indent=2) + "\n", encoding="utf8", newline="\n"
        )
        pending.replace(manifest)
        print("Updated", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--update-release",
        action="store_true",
        help=f"Write the verified {VERSION} assets to release.json.",
    )
    build(parser.parse_args().update_release)
