"""Inspect an Android SDK build with the same NDK used to link it."""
import argparse
import os
from pathlib import Path
import re
import subprocess


MACHINES = {
    "arm64-v8a": "AArch64",
    "armeabi-v7a": "ARM",
    "x86_64": "Advanced Micro Devices X86-64",
    "x86": "Intel 80386",
}
EXPORTS = {
    "pico_scribe_abi_version", "pico_scribe_last_offload",
    "pico_scribe_transcribe", "pico_scribe_transcribe_s16",
} | {"Java_dev_picoscribe_PicoScribe_" + name
     for name in ("abiVersion", "lastOffload", "recognize", "recognizeS16")}


def check(build, ndk):
    tool = "llvm-readelf.exe" if os.name == "nt" else "llvm-readelf"
    reader, = (ndk / "toolchains/llvm/prebuilt").glob("*/bin/" + tool)
    for abi, machine in MACHINES.items():
        lib = build / "jniLibs" / abi / "libpico_scribe.so"
        elf = subprocess.check_output(
            [reader, "-h", "-d", "-l", "--dyn-syms", "--wide", lib], text=True,
        )
        if not re.search(r"Machine:\s+" + re.escape(machine) + r"\s*$", elf, re.M):
            raise ValueError(f"{abi} has the wrong ELF machine")
        if re.search(r"libneuralnetworks|ANeuralNetworks|TEXTREL", elf):
            raise ValueError(f"{abi} requires a newer Android loader or NNAPI")
        exported = set(re.findall(r"GLOBAL\s+DEFAULT\s+\d+\s+(\w+)", elf))
        if missing := EXPORTS - exported:
            raise ValueError(f"{abi} missing exports {sorted(missing)}")
        load = [line.split() for line in elf.splitlines() if line.strip().startswith("LOAD ")]
        if not load or any(int(row[-1], 16) < 16384 for row in load):
            raise ValueError(f"{abi} segments need 16 KiB alignment")
        print(f"{abi} passed ELF, symbol and alignment checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--android-ndk", type=Path, required=True)
    args = parser.parse_args()
    check(args.build, args.android_ndk)
