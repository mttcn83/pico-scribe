"""Measure English word error and file throughput with one local Pico Scribe instance."""

import argparse
from dataclasses import dataclass
from hashlib import file_digest
import json
from pathlib import Path, PureWindowsPath
import re
import sys
from time import perf_counter
import unicodedata

import numpy as np
import soundfile as sf


RUNTIME = Path(__file__).resolve().parents[1] / "runtime"
WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
QUOTES = str.maketrans("‘’ʼ", "'''")


def normalized(text):
    return WORD.findall(unicodedata.normalize("NFKC", text).casefold().translate(QUOTES))


def distance(a, b):
    """Unit-cost word Levenshtein distance with one row per update."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j - 1] + (x != y)))
        previous = row
    return previous[-1]


def metric(words, errors):
    return {"words": words, "errors": errors, "wer_pct": 100 * errors / words}


def score(reference, transcript):
    result = {}
    for name, tokenize in (("raw", str.split), ("normalized", normalized)):
        ref = tokenize(reference)
        if not ref:
            raise ValueError("The reference needs at least one word.")
        result[name] = metric(len(ref), distance(ref, tokenize(transcript)))
    return result


@dataclass(frozen=True)
class Clip:
    id: str
    path: Path
    text: str
    seconds: float


def unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field.")
    return obj


def read_clip(row, root):
    if not isinstance(row, dict) or any(
        not isinstance(row.get(k), str) or not row[k].strip() for k in ("id", "audio", "text")
    ):
        raise ValueError("Expected nonempty string fields id, audio and text.")
    if not normalized(row["text"]):
        raise ValueError("The reference needs at least one word.")
    name = row["audio"]
    if "\\" in name or ":" in name or PureWindowsPath(name).anchor or ".." in Path(name).parts:
        raise ValueError("Use relative paths under the manifest directory, with forward slashes.")
    audio = (root / name).resolve(strict=True)
    if not audio.is_relative_to(root) or not audio.is_file():
        raise ValueError("Audio must be a local file under the manifest directory.")
    with sf.SoundFile(audio) as stream:
        if stream.format not in {"WAV", "WAVEX", "RF64", "FLAC"}:
            raise ValueError("Expected WAV or FLAC audio.")
        if not stream.frames or stream.channels not in (1, 2) or stream.samplerate <= 0:
            raise ValueError("Expected nonempty mono or stereo audio.")
        frames = 0
        for block in stream.blocks(blocksize=65536, dtype="float32"):
            if not np.isfinite(block).all():
                raise ValueError("Nonfinite audio sample.")
            frames += len(block)
        if frames != stream.frames:
            raise ValueError("Incomplete audio.")
        return Clip(row["id"].strip(), audio, row["text"], frames / stream.samplerate)


def read_manifest(path, seen_paths):
    path = path.resolve(strict=True)
    clips, ids = [], set()
    with path.open("rb") as stream:
        for line, data in enumerate(stream, 1):
            try:
                text = data.decode("utf-8-sig")
                if not text.strip():
                    continue
                row = json.loads(text, object_pairs_hook=unique_fields)
                clip = read_clip(row, path.parent)
                if clip.id in ids:
                    raise ValueError("Duplicate clip ID in manifest.")
                if clip.path in seen_paths:
                    raise ValueError("Repeated audio file in this evaluation.")
            except (OSError, RuntimeError, ValueError) as exc:
                raise ValueError(f"{path.name} line {line}: {exc}") from exc
            clips.append(clip)
            ids.add(clip.id)
            seen_paths.add(clip.path)
    if not clips:
        raise ValueError(f"{path.name} contains no clips.")
    return clips


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def native(runtime):
    if not (runtime / "nano.py").is_file():
        raise FileNotFoundError(f"Missing native runtime in {runtime}")
    if not (runtime / "portable/Nano.bin").is_file() or not (runtime / "ranker.bin").is_file():
        raise FileNotFoundError("Missing model files. Run python setup_model.py first.")
    sys.path.insert(0, str(runtime))
    try:
        import nano

        if Path(nano.__file__).resolve() != runtime / "nano.py":
            raise ImportError("Another nano module is loaded. Start a fresh Python process.")
        return nano.Transcriber()
    finally:
        sys.path.pop(0)


def summarize(rows):
    audio = sum(row["audio_s"] for row in rows)
    elapsed = sum(row["transcribe_s"] for row in rows)
    result = {"clips": len(rows), "audio_s": audio, "transcribe_s": elapsed, "rtfx": audio / elapsed}
    for key in ("raw", "normalized"):
        result[key] = metric(sum(row[key]["words"] for row in rows),
                             sum(row[key]["errors"] for row in rows))
    return result


def evaluate(manifests, runtime, factory=None, clock=perf_counter):
    seen = set()
    panels = [(p, digest(p), read_manifest(p, seen)) for p in manifests]
    if not panels:
        raise ValueError("At least one manifest is required.")
    runs, all_rows = [], []
    start = clock()
    with (factory or native)(runtime) as model:
        startup = clock() - start
        for path, checksum, clips in panels:
            rows = []
            for clip in clips:
                start = clock()
                try:
                    text = model(clip.path)
                except Exception as exc:
                    raise RuntimeError(f"{path.name} clip {clip.id}: {exc}") from exc
                elapsed = clock() - start
                if not isinstance(text, str) or elapsed <= 0:
                    raise RuntimeError(f"Invalid transcript or timing for clip {clip.id}.")
                rows.append({"id": clip.id, "audio_s": clip.seconds, "transcribe_s": elapsed,
                             "reference": clip.text, "transcript": text, **score(clip.text, text)})
            runs.append({"manifest": path.name, "sha256": checksum, "summary": summarize(rows), "rows": rows})
            all_rows.extend(rows)
    total = summarize(all_rows)
    total["first_clip_s"] = all_rows[0]["transcribe_s"]
    total["warm_rtfx"] = summarize(all_rows[1:])["rtfx"] if len(all_rows) > 1 else None
    return {"startup_s": startup, "summary": total, "runs": runs}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m evaluation", description=__doc__)
    parser.add_argument("manifests", nargs="+", type=Path, help="Labeled UTF-8 JSONL files")
    parser.add_argument("--runtime", type=Path, default=RUNTIME, help="Trusted native runtime directory")
    parser.add_argument("--output", type=Path, help="New JSON file including references and predictions")
    args = parser.parse_args(argv)
    try:
        dest = args.output
        if dest and (dest.exists() or dest.is_symlink() or not dest.parent.is_dir()):
            raise ValueError("Choose a new output file in an existing directory.")
        runtime = args.runtime.resolve(strict=True)
        report = evaluate(args.manifests, runtime)
        if dest:
            report["runtime_sha256"] = {
                name: digest(runtime / name)
                for name in ("portable/Nano.bin", "ranker.bin", "native.json", "speech8.cubin",
                             "metadata/tokenizer.json", "portable/source/vocab.json",
                             "nano.py", "engine.py", "ranker.py", "voice.py")
            }
            contents = json.dumps(report, indent=2, allow_nan=False)
            with dest.open("x", encoding="utf8") as out:
                out.write(contents + "\n")
    except (ImportError, OSError, ValueError, RuntimeError, AttributeError) as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")
    print(f"Model startup {report['startup_s']:.3f} s")
    for item in [*report["runs"], {"manifest": "Overall", "summary": report["summary"]}]:
        s = item["summary"]
        print(f"{item['manifest']} | {s['clips']} clips | {s['audio_s']:.2f} s audio | "
              f"{s['transcribe_s']:.3f} s elapsed | {s['rtfx']:.2f}x real time")
        for key in ("raw", "normalized"):
            m = s[key]
            print(f"  {key} WER {m['wer_pct']:.3f}% ({m['errors']}/{m['words']})")
    warm = report["summary"]["warm_rtfx"]
    if warm is not None:
        print(f"After the first clip {warm:.2f}x real time")
    return 0
