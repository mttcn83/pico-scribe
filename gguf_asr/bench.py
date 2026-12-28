"""Paired CPU screen using the release manifest. One invocation per process."""

import argparse
import hashlib
import json
import resource
import time
from pathlib import Path

import jiwer
import psutil
import soundfile as sf

from benchmarks.metrics import normalized
from benchmarks.protocol import manifest, verify_audio


def screen(data, size):
    verify_audio(data)
    rows = manifest()
    return [rows[0]] + [
        r
        for panel in ("A", "B")
        for split in ("test-clean", "test-other")
        for r in [e for e in rows if e["panel"] == panel and e["subset"] == split][
            :size
        ]
    ]


def run(args):
    import torch

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    rows = screen(args.data, args.size)
    torch.manual_seed(17)
    if args.stock:
        from .large import Original

        model = Original(args.weights)
    else:
        from .large import Large

        model = Large(args.weights)
    with args.out.open("x") as out:
        for r in rows:
            path = args.data / (r["id"] + ".flac")
            audio, _ = sf.read(path, dtype="float32")
            start = time.perf_counter_ns()
            text = model.transcribe(audio)
            ns = time.perf_counter_ns() - start
            ref = normalized(path.with_suffix(".txt").read_text())
            hyp = normalized(text)
            edits = jiwer.process_words(ref, hyp)
            row = {
                "id": r["id"],
                "panel": r["panel"],
                "split": r["subset"],
                "frames": r["frames"],
                "seconds": ns / 1e9,
                "words": len(ref.split()),
                "errors": edits.substitutions + edits.deletions + edits.insertions,
                "empty": not bool(hyp),
                "hyp": hashlib.sha256(text.encode()).hexdigest(),
                "live_rss": psutil.Process().memory_info().rss,
                "peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            }
            print(json.dumps(row), file=out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--size", type=int, choices=range(1, 65), default=8)
    p.add_argument("--stock", action="store_true")
    run(p.parse_args())
