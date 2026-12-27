"""Aggregate whole-file timings. Latency is not a microphone endpoint delay."""

import math
import re
import statistics

from .protocol import MANIFEST, NAMES, NATIVE, REFERENCES, manifest, require

PROTOCOL = "librispeech-file-v1"
RATE = 16000
FRAMES = 28745915
WORDS = 4965


def normalized(text):
    return " ".join(re.sub("[^a-z0-9' ]", " ", text.lower()).split())


def latency(times, audio_seconds):
    require(times and all(math.isfinite(t) and t > 0 for t in times), "Invalid latency")
    elapsed = math.fsum(times)
    p95 = statistics.quantiles(times, n=100, method="inclusive")[94]
    return {
        "calls": len(times),
        "timed_seconds": round(elapsed, 8),
        "rtfx": round(audio_seconds / elapsed, 2),
        "rtf": round(elapsed / audio_seconds, 8),
        "latency_mean_ms": round(1000 * elapsed / len(times), 3),
        "latency_p50_ms": round(1000 * statistics.median(times), 3),
        "latency_p95_ms": round(1000 * p95, 3),
    }


def aggregate(name, groups, sizes, passes):
    """Count words once and reject missing, shuffled or inconsistent repeats."""
    panels = {k: [r["id"] for r in manifest() if r["panel"] == k] for k in ("A", "B")}
    require(len(groups) == passes * 2, "Missing timing panel")
    transcripts = {}
    words = errors = 0
    times = []
    for index, group in enumerate(groups):
        panel = ("A", "B")[index % 2]
        calls = group["calls"]
        require(
            (group["id"], group["pass"], group["panel"])
            == (name, index // 2 + 1, panel),
            "Wrong timing panel",
        )
        require(group["manifest_sha256"] == MANIFEST, "Changed input set")
        require([c["id"] for c in calls] == panels[panel], "Missing or reordered files")
        require(
            group["gpu_samples"] == 130
            and group["ram_bytes"] > 0
            and group["vram_bytes"] > 0,
            "Incomplete memory readings",
        )
        signature = (
            [c["transcript_sha256"] for c in calls],
            group["words"],
            group["errors"],
        )
        require(
            transcripts.setdefault(panel, signature) == signature,
            "Repeated outputs differ",
        )
        if index < 2:
            words += group["words"]
            errors += group["errors"]
        times.extend(c["time"] for c in calls)
    require(words == WORDS, "Different word denominator")
    weights, ranker = sizes
    return {
        "id": name,
        "model": NAMES[name],
        "passes": passes,
        **latency(times, passes * FRAMES / RATE),
        "peak_ram_mb": round(max(g["ram_bytes"] for g in groups) / 1e6, 2),
        "peak_vram_mb": round(max(g["vram_bytes"] for g in groups) / 1e6, 2),
        "model_data_mb": round((weights + ranker) / 1e6, 2),
        "weights_bytes": weights,
        "ranker_bytes": ranker,
        "checkpoint_dtype": "Mixed quantization"
        if name == NATIVE
        else REFERENCES[name][3],
        "timing_panel_word_errors": errors,
        "timing_panel_words": words,
        "timing_panel_wer_pct": round(100 * errors / words, 3),
    }


def header():
    return {
        "protocol": PROTOCOL,
        "manifest_sha256": MANIFEST,
        "batch_size": 1,
        "unique_recordings": 256,
        "unique_speakers": 71,
        "audio_seconds_per_pass": round(FRAMES / RATE, 6),
        "gpu_samples_per_panel": 130,
        "latency": "Milliseconds per file over all timed calls. Percentiles use linear interpolation. RTF is total timed seconds divided by total audio seconds.",
        "reference_revisions": {name: spec[1] for name, spec in REFERENCES.items()},
    }
