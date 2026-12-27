"""Rebuild the offline WebAssembly engine and its HTML page."""

from pathlib import Path
from subprocess import run
import sys

here = Path(__file__).resolve().parent
run([sys.executable, "generate_weights.py"], cwd=here, check=True)
cc = [sys.executable, "-m", "ziglang", "cc"]
for name, filename, extra in [
    ("core", "core", []),
    ("core", "fast", ["-mrelaxed-simd"]),
]:
    run(
        cc
        + [
            "-target",
            "wasm32-wasi",
            "-O3",
            "-Wl,--strip-all",
            # Reserve 1 MiB for bounded, nonrecursive WASM stack frames.
            "-Wl,-z,stack-size=1048576",
            "-msimd128",
            *extra,
            "-ffast-math",
            "-mexec-model=reactor",
            name + ".c",
            "-o",
            filename + ".wasm",
        ],
        cwd=here,
        check=True,
    )
run([sys.executable, "build.py"], cwd=here, check=True)
