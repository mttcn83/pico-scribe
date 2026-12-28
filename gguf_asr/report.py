"""Check the two repeated A/B CPU runs and produce text-free aggregate evidence."""

import argparse
import json
import statistics
from pathlib import Path

from benchmarks.metrics import latency
from benchmarks.protocol import manifest


def load(folder, code, size):
    records = [
        json.loads(s) for s in (folder / f"pair-{code}.jsonl").read_text().splitlines()
    ]
    rows = manifest()
    expected = [rows[0]] + [
        r
        for p in ("A", "B")
        for d in ("test-clean", "test-other")
        for r in [e for e in rows if e["panel"] == p and e["subset"] == d][:size]
    ]
    for row, ref in zip(records, expected, strict=True):
        if (row["id"], row["panel"], row["frames"], row["split"]) != (
            ref["id"],
            ref["panel"],
            ref["frames"],
            ref["subset"],
        ):
            raise ValueError("Different inputs")
    return records[1:]


def summarize(folder, size):
    report = {}
    counts = []
    for name, code in (("cohere-full-fp32", "a"), ("pico-scribe-large-i8", "b")):
        passes = [load(folder, code + str(i), size) for i in [1, 2]]
        first = passes[0]
        for a, b in zip(*passes, strict=True):
            if any(a[key] != b[key] for key in ["words", "errors", "hyp"]):
                raise ValueError("Transcript differed across repeats")
        audio = sum(r["frames"] for r in first) / 16000
        if report and [r["words"] for r in first] != counts:
            raise ValueError("Reference word count changed")
        counts = [r["words"] for r in first]
        all_rows = [r for batch in passes for r in batch]
        timed = latency([r["seconds"] for r in all_rows], audio * 2)
        report[name] = dict(
            timed,
            passes=2,
            audio_seconds_per_pass=audio,
            seconds_by_pass=[
                round(sum(r["seconds"] for r in rows), 5) for rows in passes
            ],
            clean_errors=sum(r["errors"] for r in first if r["split"] == "test-clean"),
            other_errors=sum(r["errors"] for r in first if r["split"] == "test-other"),
            errors=sum(r["errors"] for r in first),
            words=sum(counts),
            peak_process_rss_bytes=max(r["peak_rss"] for r in all_rows),
            median_post_call_rss_bytes=int(
                statistics.median(r["live_rss"] for r in all_rows)
            ),
        )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--size", type=int, default=8, choices=range(1, 65))
    a = p.parse_args()
    print(json.dumps(summarize(a.folder, a.size), indent=2))
