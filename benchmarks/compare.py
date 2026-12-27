"""Validate both reports and reject regressions without averaging away losses."""

import math

from .metrics import FRAMES, RATE, WORDS, header
from .protocol import NAMES, NATIVE, REFERENCES, require

LOWER = (
    "timing_panel_word_errors",
    "timing_panel_wer_pct",
    "timed_seconds",
    "rtf",
    "latency_mean_ms",
    "latency_p50_ms",
    "latency_p95_ms",
    "peak_ram_mb",
    "peak_vram_mb",
    "model_data_mb",
    "weights_bytes",
    "ranker_bytes",
)
SPLITS = {
    # File count, scoring units, reference words.
    "ami_cleaned": (7715, 7715, 82348),
    "earnings22_cleaned_aa_chunked": (341, 6, 15396),
    "gigaspeech_cleaned": (18757, 18757, 397143),
    "spgispeech": (39341, 39341, 968595),
    "urgent2024": (1000, 1000, 18545),
    "monsoon_en_in": (2102, 2102, 48869),
    "voxpopuli_cleaned_aa": (628, 628, 17781),
}


def count(row, key):
    value = row[key]
    require(type(value) is int and value >= 0, f"Invalid count {key}")
    return value


def number(row, key):
    value = row[key]
    require(
        type(value) in (int, float) and math.isfinite(value) and value >= 0,
        f"Invalid measurement {key}",
    )
    return value


def validate_model(row, name, passes):
    require(row["id"] == name and row["model"] == NAMES[name], "Unexpected model")
    require(
        count(row, "passes") == passes and count(row, "calls") == passes * 256,
        f"{name}: incomplete run",
    )
    for field in (*LOWER, "rtfx"):
        value = number(row, field)
        if field not in (
            "ranker_bytes",
            "timing_panel_word_errors",
            "timing_panel_wer_pct",
        ):
            require(value > 0, f"{name}: nonpositive {field}")
    require(count(row, "timing_panel_words") == WORDS, "Changed scoring denominator")
    errors = count(row, "timing_panel_word_errors")
    require(
        row["timing_panel_wer_pct"] == round(100 * errors / WORDS, 3),
        "Inconsistent timing-panel WER",
    )
    size = count(row, "weights_bytes") + count(row, "ranker_bytes")
    require(row["model_data_mb"] == round(size / 1e6, 2), "Inconsistent model size")
    require(
        (row["ranker_bytes"] > 0) == (name == NATIVE),
        "Unexpected or missing ranking index",
    )
    dtype = "Mixed quantization" if name == NATIVE else REFERENCES[name][3]
    require(row["checkpoint_dtype"] == dtype, "Checkpoint precision changed")
    audio = FRAMES * passes / RATE
    elapsed = row["timed_seconds"]
    for key, exact, tolerance in (
        ("rtf", elapsed / audio, 5.01e-9),
        ("rtfx", audio / elapsed, 0.005001),
        ("latency_mean_ms", 1000 * elapsed / row["calls"], 0.000501),
    ):
        require(abs(row[key] - exact) <= tolerance, f"{name}: inconsistent {key}")
    require(
        row["latency_p50_ms"] <= row["latency_p95_ms"] <= 1000 * elapsed,
        f"{name}: invalid percentiles",
    )


def validated(report):
    for key, expected in header().items():
        require(
            type(report[key]) is type(expected) and report[key] == expected,
            f"Changed {key}",
        )
    for key in (
        "version",
        "hardware",
        "runtime",
        "benchmark",
        "timing",
        "scope",
        "storage",
        "memory",
    ):
        require(isinstance(report[key], str) and report[key].strip(), f"Missing {key}")
    rows = report["models"]
    require(
        isinstance(rows, list) and len(rows) == len(NAMES),
        "Missing or additional models",
    )
    result = {row["id"]: row for row in rows}
    require(result.keys() == NAMES.keys(), "Missing, duplicate or unknown model")
    for name, row in result.items():
        validate_model(row, name, 2 if name == NATIVE else 1)
    single = report["same_session_recheck"]
    validate_model(single, NATIVE, 1)
    for key in ("timing_panel_word_errors", "weights_bytes", "ranker_bytes"):
        require(single[key] == result[NATIVE][key], f"Native repeat changed {key}")
    result["same_session_recheck"] = single
    return result


def accuracy_counts(report):
    require(
        isinstance(report, dict) and report.keys() == SPLITS.keys(),
        "Different Open ASR splits",
    )
    counts = {}
    for ds, (files, units, words) in SPLITS.items():
        table = report[ds]
        require(
            isinstance(table, dict)
            and table.keys() == {"inputs", NATIVE, "stock-nano", "cohere-2"}
            and count(table, "inputs") == files,
            f"{ds}: incomplete model or input set",
        )
        for name in (NATIVE, "stock-nano", "cohere-2"):
            row = table[name]
            require(
                row["dataset"] == ds
                and count(row, "scoring_units") == units
                and count(row, "words") == count(row, "ref_len") == words,
                f"{ds}: incompatible denominator",
            )
            edits = sum(count(row, k) for k in ("sub", "del", "ins"))
            require(
                edits == count(row, "errors") == count(row, "total"),
                f"{ds}: inconsistent edits",
            )
            rate = edits / words
            require(
                math.isclose(number(row, "err_rate"), rate, rel_tol=1e-12)
                and math.isclose(number(row, "wer_pct"), 100 * rate, rel_tol=1e-12)
                and number(row, "wer") == round(100 * rate, 2),
                f"{ds}: inconsistent WER",
            )
            counts[(ds, name)] = edits
    return counts


def compare(baseline, candidate, accuracy_before=None, accuracy_after=None):
    before = validated(baseline)
    after = validated(candidate)
    for key in ("hardware", "runtime"):
        require(baseline[key] == candidate[key], f"Different {key}")
    losses = []
    for name, old in before.items():
        new = after[name]
        for key in (*LOWER, "rtfx"):
            worse = new[key] < old[key] if key == "rtfx" else new[key] > old[key]
            if worse:
                losses.append(f"{name} {key} regressed from {old[key]} to {new[key]}")
    require(
        (accuracy_before is None) == (accuracy_after is None),
        "Supply both accuracy reports",
    )
    if accuracy_before is not None:
        old = accuracy_counts(accuracy_before)
        new = accuracy_counts(accuracy_after)
        for key, errors in old.items():
            if new[key] > errors:
                losses.append(
                    f"{key[0]} {key[1]} edits rose from {errors} to {new[key]}"
                )
    return losses
