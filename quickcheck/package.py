"""Build a release kit only from the listed public files and pinned inputs."""
import argparse
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from benchmarks.protocol import ROOT, digest, manifest, require, verify_audio
from .run import SDK_SHA

ASSETS = {
    "uv-0.14.0.zip": (
        "https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-pc-windows-msvc.zip",
        "4599e5fcab7f4eb1c1524c2ead0a95f825971b5d32015cdc22477193b4b7e27f"),
    "uv-LICENSE-MIT-0.14.0": (
        "https://raw.githubusercontent.com/astral-sh/uv/0.14.0/LICENSE-MIT",
        "1cc45f0d9906624c92d834f7890c75f1f6fc6e5216743a8a26cb089dd0ca72b3"),
    "downloaded-sdk.zip": (
        "https://github.com/mttcn83/pico-scribe/releases/download/v1.1.0-preview.1/"
        "Pico-Scribe-SDK-v1.1.0-preview.1.zip",
        "32a8588e480d088927a442e03adde6817ed4562c7af8a646ead8eb7ece3309c7"),
}
SOURCES = (
    "LICENSE", "licenses/Apache-2.0.txt", "setup_model.py", "release.json",
    "quickcheck/__init__.py", "quickcheck/run.py", "runtime/NOTICES.txt",
    "runtime/requirements.txt", "runtime/native.json",
    "runtime/portable/source/vocab.json", "runtime/speech8.cubin", "runtime/device.py",
    "runtime/engine.py", "runtime/nano.py", "runtime/ranker.py", "runtime/voice.py",
    "benchmarks/__init__.py", "benchmarks/__main__.py", "benchmarks/compare.py",
    "benchmarks/gpu_memory.py", "benchmarks/metrics.py", "benchmarks/protocol.py",
    "benchmarks/worker.py", "benchmarks/requirements.txt", "benchmarks/utterances.csv",
)


def fetch(name):
    url, expected = ASSETS[name]
    path = ROOT / "dist" / name
    if not path.exists():
        with urlopen(url, timeout=120) as response:
            data = response.read()
        require(sha256(data).hexdigest() == expected, f"Wrong download for {name}")
        path.write_bytes(data)
    require(digest(path) == expected, f"Wrong cached {name}")
    return path


def build(data, output):
    verify_audio(data)
    (ROOT / "dist").mkdir(exist_ok=True)
    require(output.suffix.lower() == ".zip", "Pick a .zip output path")
    checksum_file = output.with_suffix(".zip.sha256")
    require(not checksum_file.exists(), "Use a fresh checksum path")
    with ZipFile(fetch("uv-0.14.0.zip")) as archive:
        uv = archive.read("uv.exe")
    with ZipFile(fetch("downloaded-sdk.zip")) as archive:
        sdk = archive.read("windows-x64/pico_scribe.dll")
    require(sha256(sdk).hexdigest() == SDK_SHA, "Wrong Windows DLL")
    with ZipFile(output, "x") as bundle:
        def add(name, contents):
            item = ZipInfo("Pico Scribe Benchmarks/" + name)
            item.compress_type = ZIP_DEFLATED
            item.create_system = 0
            bundle.writestr(item, contents)

        for name in ("Run benchmark.cmd", "Read me.txt"):
            text = (ROOT / "quickcheck" / name).read_text(encoding="utf8")
            add(name, text.replace("\n", "\r\n").encode("ascii"))
        for name in SOURCES:
            add("files/" + name, (ROOT / name).read_bytes())
        add("files/uv.exe", uv)
        add("files/licenses/uv-MIT.txt", fetch("uv-LICENSE-MIT-0.14.0").read_bytes())
        add("files/pico_scribe.dll", sdk)
        for row in manifest():
            for suffix, field in ((".flac", "flac_sha256"), (".txt", "reference_sha256")):
                name = row["id"] + suffix
                contents = (data / name).read_bytes()
                require(sha256(contents).hexdigest() == row[field], f"Changed {name}")
                add("files/recordings/" + name, contents)
    with ZipFile(output) as archive:
        require(archive.testzip() is None, "Failed ZIP integrity check")
    checksum = f"{digest(output)}  {output.name}\n"
    with checksum_file.open("x", encoding="ascii", newline="\n") as stream:
        stream.write(checksum)
    print(checksum.strip())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Verified output of python -m benchmarks prepare")
    parser.add_argument("output", type=Path, help="New ZIP file")
    args = parser.parse_args()
    build(args.data, args.output)
