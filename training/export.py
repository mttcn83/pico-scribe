"""Legacy only. Export an adapter into existing FP32 ranges in a copy of Nano.bin."""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from .layout import PACK, PORTABLE_META, Runtime, digest, file_hash, load_adapter, require

# Keep runtime dependencies and sources. Old HTML and measurements do not apply
# to the new model. No optimizer state, training data, or extra checkpoints.
FILES = (
    "nano.py", "device.py", "ranker.py", "ranker.bin", "voice.py", "gpu_memory.py",
    "compile_kernel.py", "speech8.cubin", "speech.cu", "beam.cu", "short.cu",
    "large.cu", "expand.cu", "features.cu", "NOTICES.txt", "requirements.txt",
    "build_studio.py", "studio_server.py", "bundle.py", "portable/Readme.txt",
)
PORTABLE_FILES = (
    "build.py", "compile_runtime.py", "core.c", "expand.h", "generate_weights.py",
    "layout.html", "loader.js", "source.js", "vocab.json", "worker.js", "weights.h",
    "core.wasm", "fast.wasm", "test_expand.py",
)


def support_paths(root):
    for name in FILES:
        if (root / name).is_file():
            yield Path(name)
    for name in PORTABLE_FILES:
        p = PORTABLE_META.parent / name
        if (root / p).is_file():
            yield p
    for folder in ("metadata", "studio"):
        for p in sorted((root / folder).rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith("."):
                yield p.relative_to(root)


def copy_support(root, stage):
    for p in support_paths(root):
        source = root / p
        require(source.resolve(strict=True).is_relative_to(root), "Support file outside runtime")
        out = stage / p
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, out)
        require(file_hash(source) == file_hash(out), f"Bad runtime copy: {p}")
    for name in ("nano.py", "device.py", "ranker.py", "ranker.bin", "voice.py",
                 "metadata/tokenizer.json", "speech8.cubin"):
        require((stage / name).is_file(), f"Missing runtime component: {name}")


def patched_spans(data, slots, adapter):
    view = memoryview(data)
    start = 0
    for slot in slots:
        yield view[start:slot.offset]
        yield adapter.tensors[slot.name].tobytes()
        start = slot.offset + slot.size
    yield view[start:]


def write_pack(runtime, adapter, stage):
    layout = deepcopy(runtime.layout)
    (stage / PACK).parent.mkdir(exist_ok=True)
    with (stage / PACK).open("xb") as f:
        for i, data in runtime.blocks():
            h = sha256()
            start = f.tell()
            for piece in patched_spans(data, runtime.slots[i], adapter):
                h.update(piece)
                f.write(piece)
            require(f.tell() == start + len(data), f"Block size changed at {i}")
            layout["blocks"][i][1] = h.hexdigest()
            del data, piece
    meta = (runtime.raw if runtime.layout == layout
            else json.dumps(layout, indent=1, sort_keys=True).encode())
    engine = runtime.engine.replace(runtime.meta_sha.encode(), digest(meta).encode())
    (stage / "native.json").write_bytes(meta)
    (stage / PORTABLE_META).parent.mkdir(parents=True, exist_ok=True)
    (stage / PORTABLE_META).write_bytes(meta)
    (stage / "engine.py").write_bytes(engine)


def verify_changes(source, candidate):
    """Check every immutable byte and both sets of adapters from disk."""
    expected = deepcopy(source.layout)
    expected["blocks"] = candidate.layout["blocks"]
    require(expected == candidate.layout, "Metadata changed outside block checksums")
    require(source.slots == candidate.slots, "Different adapter offsets")
    changed = 0
    for (i, before), (j, after) in zip(source.blocks(), candidate.blocks(), strict=True):
        require(i == j and len(before) == len(after), "Mismatched blocks")
        left, right = memoryview(before), memoryview(after)
        start = 0
        for slot in source.slots[i]:
            require(left[start:slot.offset] == right[start:slot.offset],
                    f"Unexpected change in block {i}")
            end = slot.offset + slot.size
            changed += left[slot.offset:end] != right[slot.offset:end]
            start = end
        require(left[start:] == right[start:], f"Unexpected change in block {i}")
        del left, right, before, after
    return changed


def build_portable(stage, layout):
    """Run the trusted build scripts. This layout keeps both WASM binaries usable."""
    for name in ("core.wasm", "fast.wasm"):
        require((stage / PORTABLE_META.parent / name).is_file(),
                "Build the matching WASM first with portable/source/compile_runtime.py")
    views = stage / PORTABLE_META.parent / "weights.h"
    expected = views.read_text(encoding="utf-8") if views.exists() else None
    for script in ("portable/source/generate_weights.py", "portable/source/build.py",
                   "build_studio.py"):
        result = subprocess.run([sys.executable, "-B", script], cwd=stage, capture_output=True)
        require(result.returncode == 0,
                f"{script} failed: {result.stderr.decode(errors='replace')}")
        if script.endswith("generate_weights.py") and expected is not None:
            require(views.read_text(encoding="utf-8") == expected,
                    "Generated weight layout changed. Recompile the matching WASM first.")
    html = (stage / "portable/Nano.html").read_text(encoding="utf-8")
    # A legacy builder chooses its own studio filename in the fresh staging tree.
    pages = [p for p in (stage / "portable").glob("*.html") if p.name != "Nano.html"]
    require(len(pages) == 1, "Expected a single generated studio page")
    studio = pages[0].read_text(encoding="utf-8")
    worker = html.partition('<script id="worker" type="text/plain">')[2].partition("</script>")[0]
    require(worker and worker in studio and "const assets=" in worker, "Mismatched studio worker")
    assets = json.JSONDecoder().raw_decode(worker.split("const assets=", 1)[1])[0]
    largest = max(size for size, _ in layout["blocks"][2:])
    with (stage / PACK).open("rb") as f:
        for i, ((start, size, chunks, pad), (n, _)) in enumerate(
                zip(assets["parts"], layout["blocks"], strict=True)):
            require(start == f.tell() and size == n, f"Bad browser part {i}")
            require(pad == (largest - n if i >= 2 else 0), f"Bad browser pad {i}")
            for count, checksum in chunks:
                require(0 < count <= 1 << 20 and digest(f.read(count)) == checksum,
                        f"Bad browser chunk in part {i}")
            require(f.tell() == start + size, f"Incorrect part length {i}")
        require(not f.read(1), "Unexpected extra portable bytes")
    return {name: file_hash(stage / name) for name in (
        "portable/Nano.html", pages[0].relative_to(stage).as_posix(),
        "portable/source/core.wasm", "portable/source/fast.wasm",
    )}


def export_runtime(runtime, checkpoint, output, portable):
    require(not runtime.compact,
            "Compact runtimes have no adapter slots. Use the checkpoint with python -m training.score --seed.")
    dest = Path(output).resolve()
    require(not dest.exists(), "Output already exists")
    require(not dest.is_relative_to(runtime.root), "Choose an output outside the runtime")
    require(not dest.is_relative_to(Path(checkpoint).resolve()), "Choose an output outside the adapter")
    adapter = load_adapter(Path(checkpoint), runtime.slots)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "new"
        stage.mkdir()
        copy_support(runtime.root, stage)
        write_pack(runtime, adapter, stage)
        candidate = Runtime(stage, checkpoint)
        changed = verify_changes(runtime, candidate)
        require(candidate.seed.sha256 == adapter.sha256, "Adapter changed during export")
        report = {
            "source": runtime.report(),
            "candidate": candidate.report(),
            "changed_tensors": changed,
            "portable": build_portable(stage, candidate.layout) if portable else None,
        }
        (stage / "export.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        stage.rename(dest)
    return report
