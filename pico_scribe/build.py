"""Build desktop bindings from the pinned CUDA runtime and the native C SDK."""
from pathlib import Path
import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile

from sdk import generate

RUNTIME = Path(__file__).resolve().parents[1] / "runtime"
OUT = Path(__file__).resolve().parent / "_generated"
SUFFIX = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")

def library_path():
    # A checkout may be shared by Windows and WSL, or updated between runs.
    # Never reuse a library compiled from a different SDK or target.
    digest = hashlib.sha256()
    for path in (Path(__file__), generate.SDK / "generate.py", generate.SDK / "pico_scribe.h",
                 generate.SDK / "simd.h", generate.SDK / "nnapi.h", generate.SDK / "adapter.c",
                 generate.SRC / "core.c", generate.SRC / "weights.h", generate.SRC / "expand.h",
                 generate.SRC / "native.json", generate.SRC / "vocab.json"):
        digest.update(path.read_bytes())
    return OUT / f"{sysconfig.get_platform()}-{digest.hexdigest()[:16]}{SUFFIX}"


def bindings():
    """Keep benchmark sources byte-identical. Adapt only host imports and paths."""
    OUT.mkdir(exist_ok=True)
    root = 'Path(__file__).resolve().parents[2] / "runtime"'
    local = "Path(__file__).resolve().parent"
    changes = {
        "device": [
            ("import ctypes as c", "import ctypes as c\nfrom pico_scribe import CUDAUnavailable, _driver"),
            ('c.WinDLL("nvcuda.dll")', '_driver()'),
            ('raise RuntimeError(f"CUDA error', 'raise CUDAUnavailable(f"CUDA error'),
            ('raise RuntimeError(\n', 'raise CUDAUnavailable(\n'),
            ("Nano needs SM 12.0 for native inference. Open the included Nano.html on this device.",
             "The bundled CUDA kernel requires SM 12.0."),
        ],
        "engine": [(local, root), ("from device import", "from .device import")],
        "nano": [(local, root), ("from engine import", "from .engine import"),
                 ("from voice import", "from runtime.voice import"),
                 ("from ranker import", "from runtime.ranker import")],
        "studio_server": [
            (local, root), ("from nano import Transcriber", "from pico_scribe import Transcriber"),
            ('if os.name != "nt":\n        return None',
             'if os.name != "nt":\n        from pico_scribe import resident_bytes\n        return resident_bytes()'),
            ('else "Model ready."', 'else f"Model ready ({f.result().backend.upper()})."'),
            ('content = path.read_bytes()',
             'from pico_scribe import studio_asset\n            content = studio_asset(path)'),
        ],
    }
    for name, edits in changes.items():
        source = generate.read(RUNTIME / (name + ".py"))
        for old, new in edits:
            source = generate.replace_once(source, old, new)
        output = OUT / (name + ".py")
        compile(source, str(output), "exec")
        if not output.exists() or generate.read(output) != source:
            with tempfile.TemporaryDirectory(dir=OUT) as tmp:
                staged = Path(tmp) / output.name
                staged.write_text(source, encoding="utf8", newline="\n")
                staged.replace(output)


def compiler():
    if os.environ.get("CC"):
        return [os.environ["CC"]]
    if shutil.which("clang"):
        return ["clang"]
    if shutil.which("zig"):
        return ["zig", "cc"]
    if importlib.util.find_spec("ziglang"):
        return [sys.executable, "-m", "ziglang", "cc"]
    if shutil.which("gcc"):
        return ["gcc"]
    raise RuntimeError("Install Clang or run python -m pip install ziglang, then retry.")


def build_cpu():
    """Compile for this host once. Never expose a partial library to another process."""
    library = library_path()
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        folder = Path(tmp)
        source = folder / "pico_scribe.c"
        source.write_text(generate.generate(), encoding="utf8")
        shutil.copyfile(generate.SDK / "pico_scribe.h", folder / "pico_scribe.h")
        flags = ["-std=c11", "-O3", "-fno-strict-aliasing", "-ffp-contract=off", "-fno-math-errno"]
        if os.name == "nt":
            flags += ["-DPICO_SCRIBE_BUILD_DLL", "-shared"]
        else:
            flags += ["-fPIC", "-dynamiclib" if sys.platform == "darwin" else "-shared"]
        dest = folder / library.name
        args = compiler() + flags + [str(source), "-o", str(dest)]
        if os.name != "nt":
            args.append("-lm")
        subprocess.run(args, cwd=folder, check=True)
        dest.replace(library)
    return library


if __name__ == "__main__":
    bindings()
    print("Built", build_cpu().name)
