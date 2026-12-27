"""Offline CPU integration test for external compact or legacy embedded adapters."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from safetensors.numpy import save_file

from training.export import export_runtime
from training.layout import BASE, CONFIG, PACK, PORTABLE_META, WEIGHTS, Runtime, file_hash, require


def external(runtime):
    """An edited external checkpoint can be reattached without changing the pack."""
    with TemporaryDirectory() as temp:
        seed = Path(temp)
        tensors = runtime.seed.tensors.copy()
        name = next(k for k in tensors if k.endswith(".lora_B.weight"))
        tensors[name] = tensors[name].copy()
        tensors[name].flat[0] = 1.0 if tensors[name].flat[0] == 0 else 0.0
        (seed / BASE).write_text(runtime.meta_sha, encoding="ascii")
        (seed / CONFIG).write_bytes(runtime.seed.config)
        save_file(tensors, str(seed / WEIGHTS), metadata={"format": "pt"})
        reloaded = Runtime(runtime.root, seed)
        require(reloaded.seed.sha256 != runtime.seed.sha256, "Expected a different checkpoint")
        require(reloaded.verify()["pack_sha256"] == runtime.pack_sha, "Compact weights changed")
        for key in tensors:
            require(np.array_equal(tensors[key], reloaded.seed.tensors[key]), f"Bad tensor {key}")
        (seed / BASE).write_text("0" * 64, encoding="ascii")
        try:
            Runtime(runtime.root, seed)
        except ValueError as exc:
            require("different native.json" in str(exc), "Unexpected mismatch error")
        else:
            raise AssertionError("A checkpoint for another pack was accepted")


def identity(runtime, seed):
    with TemporaryDirectory() as temp:
        dest = Path(temp) / "copy"
        report = export_runtime(runtime, seed, dest, False)
        require(report["changed_tensors"] == 0, "Identity export changed tensors")
        require(report["candidate"] == report["source"], "Identity export changed metadata")
        for name in (PACK, "native.json", "engine.py", PORTABLE_META):
            if (runtime.root / name).exists():
                require(file_hash(runtime.root / name) == file_hash(dest / name),
                        f"Identity export changed {name}")
        require(not (dest / "portable/Nano.html").exists(), "Copied stale HTML")
        try:
            export_runtime(runtime, seed, dest, False)
        except ValueError as exc:
            require("already exists" in str(exc), "Unexpected overwrite error")
        else:
            raise AssertionError("Overwrote an existing package")


def probe(runtime, portable):
    # Change just the first FP32 scalar of the final encoder adapter. This is a
    # test fixture only. TemporaryDirectory removes the entire candidate.
    block = len(runtime.slots) - 1
    slot = runtime.slots[block][-1]
    offset = sum(n for n, _ in runtime.layout["blocks"][:block]) + slot.offset
    tensors = runtime.seed.tensors.copy()
    values = tensors[slot.name].copy()
    old = values.flat[0]
    values.flat[0] = np.nextafter(old, np.float32(0 if old else 1))
    tensors[slot.name] = values
    with TemporaryDirectory() as temp:
        seed = Path(temp) / "probe"
        seed.mkdir()
        (seed / CONFIG).write_bytes(runtime.seed.config)
        save_file(tensors, str(seed / WEIGHTS), metadata={"format": "pt"})
        try:
            Runtime(runtime.root, seed).verify()
        except ValueError as exc:
            require("seed does not match" in str(exc), "Unexpected mismatch error")
        else:
            raise AssertionError("A mismatched seed was accepted")
        dest = Path(temp) / "copy"
        report = export_runtime(runtime, seed, dest, portable)
        require(report["changed_tensors"] == 1, "Expected exactly one changed tensor")
        require(report["source"]["pack_sha256"] != report["candidate"]["pack_sha256"],
                "Pack digest unchanged after edit")
        require(report["candidate"] == Runtime(dest, seed).verify(), "Unexpected readback")
        with (runtime.root / PACK).open("rb") as src, (dest / PACK).open("rb") as out:
            while src.tell() < offset:
                size = min(1 << 20, offset - src.tell())
                chunk = src.read(size)
                require(len(chunk) == size and chunk == out.read(size), "Changed before test scalar")
            require(src.read(4) == old.tobytes(), "Source value changed")
            require(out.read(4) == values.flat[0].tobytes(), "Test value missing")
            while chunk := src.read(1 << 20):
                require(chunk == out.read(len(chunk)), "Changed after test scalar")
            require(not out.read(1), "Unexpected trailing bytes")
        return report["portable"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime", type=Path, default=Path("runtime"))
    p.add_argument("--seed", type=Path, help="Local checkpoint. Required for legacy runtimes.")
    p.add_argument("--portable", action="store_true", help="Test legacy embedded-adapter builders")
    args = p.parse_args()
    runtime = Runtime(args.runtime, args.seed)
    before = runtime.verify()
    if runtime.compact:
        if args.portable:
            p.error("Compact browser weights do not have embedded adapters.")
        external(runtime)
        require(before == Runtime(args.runtime, args.seed).verify(), "Source changed during test")
        print(json.dumps({"external_checkpoint": "pass", "source": before}, indent=2))
        return
    identity(runtime, args.seed)
    html_hashes = probe(runtime, args.portable)
    require(before == Runtime(args.runtime, args.seed).verify(), "Source changed during test")
    print(json.dumps({"identity": "pass", "one_scalar": "pass", "source": before,
                      "portable": html_hashes}, indent=2))


if __name__ == "__main__":
    main()
