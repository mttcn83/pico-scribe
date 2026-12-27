"""Build the versioned C ABI for this desktop or cross-compile with Zig."""

import argparse
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

if __package__:
    from . import generate
else:
    import generate


TARGETS = (
    "x86_64-linux-gnu",
    "aarch64-linux-gnu",
    "x86_64-windows-gnu",
    "aarch64-windows-gnu",
    "x86_64-macos",
    "aarch64-macos",
)


def compiler(target):
    if target == "native":
        if not (cc := shutil.which("clang")):
            raise SystemExit("Install Clang or use --target with Zig.")
        return [cc]
    if (zig := shutil.which("zig")):
        cmd = [zig]
    elif importlib.util.find_spec("ziglang"):
        cmd = [sys.executable, "-m", "ziglang"]
    else:
        raise SystemExit("Cross-compiling requires Zig or the ziglang Python package.")
    return cmd + ["cc", "-target", target, "-mcpu=baseline"]


def build(directory, target):
    output = directory.resolve() / target
    output.mkdir(parents=True, exist_ok=True)
    flags = [
        "-std=c11", "-O3", "-fno-strict-aliasing", "-ffp-contract=off",
        "-fno-math-errno", "-fvisibility=hidden", "-shared",
    ]
    system = sys.platform if target == "native" else target.split("-")[1]
    # Omit build paths and debug metadata from distributable libraries.
    if target != "native" or system in ("windows", "win32"):
        flags.append("-s")
    if system in ("windows", "win32"):
        library = "pico_scribe.dll"
        flags.extend(["-DPICO_SCRIBE_BUILD_DLL", "-Wl,--out-implib,pico_scribe.lib"])
        if target == "native":
            flags.append("-Wl,--no-insert-timestamp")
    elif system in ("macos", "darwin"):
        library = "libpico_scribe.dylib"
        flags.extend(["-fPIC", "-Wl,-install_name,@rpath/" + library])
    else:
        library = "libpico_scribe.so"
        flags.extend(["-pthread", "-fPIC", "-Wl,-soname," + library, "-Wl,--no-undefined"])
    # Keep each header beside its matching library. A failed compile must
    # never leave an old library paired with a newer header.
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        staging = Path(tmp)
        source = staging / "pico_scribe.c"
        source.write_text(generate.generate(), encoding="utf-8")
        shutil.copyfile(generate.SDK / "pico_scribe.h", staging / "pico_scribe.h")
        cmd = compiler(target) + flags + [str(source), "-o", str(staging / library)]
        if system not in ("windows", "win32"):
            cmd.append("-lm")
        subprocess.run(cmd, check=True, cwd=staging)
        if system in ("windows", "win32"):
            (staging / "pico_scribe.lib").replace(output / "pico_scribe.lib")
        (staging / library).replace(output / library)
        (staging / "pico_scribe.h").replace(output / "pico_scribe.h")
    for file in ("LICENSE", "runtime/NOTICES.txt", "licenses/Apache-2.0.txt"):
        path = generate.SDK.parent / file
        shutil.copyfile(path, output / path.name)
    return output / library


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--target", action="append", choices=("native", *TARGETS))
    options = parser.parse_args()
    for target in options.target or ["native"]:
        print(build(options.directory.resolve(), target), flush=True)
