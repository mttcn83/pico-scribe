"""Collect release libraries, the generated C ABI and mobile bindings."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import generate


ROOT = generate.SDK.parent
DESKTOP = {
    "native": "windows-x64",
    "aarch64-windows-gnu": "windows-arm64",
    "x86_64-linux-gnu": "linux-x64",
    "aarch64-linux-gnu": "linux-arm64",
    "x86_64-macos": "macos-x64",
    "aarch64-macos": "macos-arm64",
}


def package(build, output):
    """Package a Windows x64 host build and the cross-compiled targets."""
    source = build / "source"
    if (source / "pico_scribe.c").read_text(encoding="utf8") != generate.generate():
        raise ValueError("Regenerate SDK source before packaging")
    manifest = (ROOT / "release.json").read_bytes()
    version = json.loads(manifest)["version"]
    base = f"https://github.com/mttcn83/pico-scribe"
    contents = {"release.json": manifest}
    for name in ("LICENSE", "runtime/NOTICES.txt", "licenses/Apache-2.0.txt"):
        contents[name] = (ROOT / name).read_bytes()
    header = (generate.SDK / "pico_scribe.h").read_bytes()
    for name in ("pico_scribe.c", "pico_scribe.h"):
        data = (source / name).read_bytes()
        contents[f"native/{name}"] = data
        contents[f"apple/Sources/CPicoScribe/{name}"] = data
    if contents["native/pico_scribe.h"] != header:
        raise ValueError("Generated headers changed")
    for target, folder in DESKTOP.items():
        directory = build / "desktop" / target
        if (directory / "pico_scribe.h").read_bytes() != header:
            raise ValueError(f"Wrong header in {target}")
        if folder.startswith("windows"):
            names = ("pico_scribe.dll", "pico_scribe.lib")
        elif folder.startswith("linux"):
            names = ("libpico_scribe.so",)
        else:
            names = ("libpico_scribe.dylib",)
        for name in names:
            contents[f"{folder}/{name}"] = (directory / name).read_bytes()
    for name in ("Package.swift", "Sources/CPicoScribe/include/CPicoScribe.h",
                 "Sources/PicoScribe/PicoScribe.swift", "Tests/PicoScribeTests/PicoScribeTests.swift"):
        contents[f"apple/{name}"] = (generate.SDK / "apple" / name).read_bytes()
    for abi in generate.ANDROID_ABIS:
        name = f"jniLibs/{abi}/libpico_scribe.so"
        contents[f"android/{name}"] = (source / name).read_bytes()
    binding = "java/dev/picoscribe/PicoScribe.java"
    contents[f"android/{binding}"] = (source / binding).read_bytes()
    if contents[f"android/{binding}"] != (generate.SDK / "android/PicoScribe.java").read_bytes():
        raise ValueError("Android SDK binding changed")
    contents["README.md"] = f"""# Pico Scribe {version} native SDK

[Integration guide]({base}/blob/{version}/sdk/README.md) · [Release files]({base}/releases/tag/{version})

Extract [Pico-Scribe.zip]({base}/releases/download/{version}/Pico-Scribe.zip)
separately. Verify Nano.bin against release.json before passing its local path to the app.
The SDK accepts 16 kHz mono float or mono and stereo PCM16, with 480 to 256,000
frames per call. Schedule one call at a time on a background thread.

- On desktop, include native/pico_scribe.h and link the library from the matching platform folder.
- On Android API 21+, copy the contents of android/ to app/src/main/. See the [Android guide]({base}/blob/{version}/sdk/ANDROID.md).
- For iOS 15+ and macOS 12+, add apple/ as a local Swift package. The generated C source is already in place. See the [Apple guide]({base}/blob/{version}/sdk/apple/README.md) for testing status.

See LICENSE, runtime/NOTICES.txt and licenses/Apache-2.0.txt for terms and credits.
""".encode("utf8")
    contents["SHA256SUMS"] = "".join(
        f"{sha256(data).hexdigest()}  {name}\n" for name, data in sorted(contents.items())
    ).encode("ascii")
    target = output / f"Pico-Scribe-SDK-{version}.zip"
    checksum = target.with_suffix(".zip.sha256")
    if checksum.exists():
        raise FileExistsError(checksum)
    with ZipFile(target, "x") as archive:
        for name, data in sorted(contents.items()):
            member = ZipInfo(name)
            member.create_system = 0
            archive.writestr(member, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    with ZipFile(target) as archive:
        if any(archive.read(name) != data for name, data in contents.items()):
            raise ValueError("SDK ZIP verification failed")
    with checksum.open("x", encoding="ascii", newline="\n") as out:
        print(f"{sha256(target.read_bytes()).hexdigest()}  {target.name}", file=out)
    print(checksum.read_text(encoding="ascii").strip())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    package(args.build, args.output)
