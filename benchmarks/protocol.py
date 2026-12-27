"""Frozen audio order, references, and checkpoint revisions. No CUDA imports."""

import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MANIFEST = "138b4be6a9523c181e6f07e4ebdcef76860868a3c2daf282ef54e37e579cb198"
REVISION = "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"
SHARDS = {
    "train-clean-100": (
        "clean/train.100/0000.parquet",
        "3098c6e44d1d49f8c62bd123775f1c492bda2cabd80f3ee70fe7800572371401",
    ),
    "test-clean": (
        "clean/test/0000.parquet",
        "7113aa4c3cf963fb54697145719a7725f984c8836d1c494a554cbb9f1a017df0",
    ),
    "test-other": (
        "other/test/0000.parquet",
        "38e0c86a8104585c577badd707ca4331e20fa2c645f46180af0b7bcdecff9249",
    ),
}
NATIVE = "pico-scribe"
NAMES = {
    NATIVE: "Pico Scribe",
    "stock-nano": "Cohere Transcribe 2.0 Nano",
    "cohere-2": "Cohere Transcribe 2.0",
    "parakeet-v2": "Parakeet TDT 0.6B v2 (HF conversion)",
    "whisper-turbo": "Whisper large-v3 Turbo",
}
# Repository, revision, checkpoint digest and floating point storage precision.
REFERENCES = {
    "stock-nano": (
        "CohereLabs/cohere-transcribe-2.0-nano",
        "d99838e261282b5198596c33d7a106ca66230ff0",
        "4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14",
        "BF16",
    ),
    "cohere-2": (
        "CohereLabs/cohere-transcribe-2.0",
        "e7a14c47621a0b2f905fe22e42f601ac0e218201",
        "fa297096a0ca09110b7d21c89a8987ed5e8bfbd377809221dd45f0da11319e30",
        "BF16",
    ),
    "parakeet-v2": (
        "ai-and-i-project/parakeet-tdt-0.6b-v2-hf",
        "72a7290b5a7594bb7cdd109694d184d108c8a260",
        "3c2a38d036577299e96c23567d9d169eaa78b9d128c16f4fd72d759a72cab28d",
        "FP32",
    ),
    "whisper-turbo": (
        "openai/whisper-large-v3-turbo",
        "41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
        "542566a422ae4f3fd23f1ba11add198fca01bbf82e66e6a2857b3f608b1eb9d1",
        "FP16",
    ),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    def unique(items):
        obj = dict(items)
        require(len(obj) == len(items), "Duplicate JSON key")
        return obj

    report = json.loads(path.read_bytes(), object_pairs_hook=unique)
    require(isinstance(report, dict), f"Expected a JSON object in {path.name}")
    return report


def write(path, data):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def manifest():
    raw = (HERE / "utterances.csv").read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(raw).hexdigest() == MANIFEST, "Different timing manifest")
    rows = list(csv.DictReader(io.StringIO(raw.decode("ascii"))))
    require(len({r["id"] for r in rows}) == len(rows) == 257, "Wrong utterance set")
    for row in rows:
        row["frames"] = int(row["frames"])
    for panel in ("A", "B"):
        counts = Counter(r["subset"] for r in rows if r["panel"] == panel)
        require(counts == {"test-clean": 64, "test-other": 64}, "Wrong panel")
    return rows


def verify_audio(data):
    import soundfile as sf

    for row in manifest():
        path = data / (row["id"] + ".flac")
        require(digest(path) == row["flac_sha256"], f"Changed audio {row['id']}")
        info = sf.info(path)
        require(
            (info.samplerate, info.channels, info.frames) == (16000, 1, row["frames"]),
            "Wrong FLAC format",
        )
        label = path.with_suffix(".txt")
        require(
            digest(label) == row["reference_sha256"], f"Changed reference {row['id']}"
        )


def prepare(data, shards=None, offline=False):
    import pyarrow.parquet as pq

    rows = manifest()
    data.mkdir(parents=True, exist_ok=False)
    for subset, (rel, expected) in SHARDS.items():
        if shards is None:
            from huggingface_hub import hf_hub_download

            path = Path(
                hf_hub_download(
                    "openslr/librispeech_asr",
                    rel,
                    repo_type="dataset",
                    revision=REVISION,
                    local_files_only=offline,
                )
            )
        else:
            path = shards / rel
        require(digest(path) == expected, f"Unexpected Parquet shard {rel}")
        selected = {row["id"] for row in rows if row["subset"] == subset}
        for batch in pq.ParquetFile(path).iter_batches(
            32, columns=["id", "text", "audio"]
        ):
            for example in batch.to_pylist():
                uid = example["id"]
                if uid not in selected:
                    continue
                with (data / (uid + ".flac")).open("xb") as out:
                    out.write(example["audio"]["bytes"])
                with (data / (uid + ".txt")).open("xb") as out:
                    out.write(example["text"].strip().lower().encode("utf8"))
    verify_audio(data)
    print("Verified 256 timed recordings and one separate warmup.")


def checkpoints(offline):
    from huggingface_hub import snapshot_download

    sizes = {}
    for name, (repo, revision, expected, _) in REFERENCES.items():
        root = Path(
            snapshot_download(
                repo,
                revision=revision,
                local_files_only=offline,
                allow_patterns=[
                    "model.safetensors",
                    "config.json",
                    "generation_config.json",
                    "processor_config.json",
                    "preprocessor_config.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "special_tokens_map.json",
                    "chat_template.jinja",
                    "alignment_tokenizer/*.json",
                    "added_tokens.json",
                    "normalizer.json",
                    "merges.txt",
                    "vocab.json",
                ],
            )
        )
        weights = root / "model.safetensors"
        require(digest(weights) == expected, f"Changed checkpoint for {name}")
        require(
            (root / "config.json").is_file() and (root / "tokenizer.json").is_file(),
            f"Missing files for {name}",
        )
        sizes[name] = (weights.stat().st_size, 0)
    release = read(ROOT / "release.json")
    source = ROOT / "runtime"
    weights = source / "portable/Nano.bin"
    ranker = source / "ranker.bin"
    for asset in (weights, ranker):
        expected = release["files"][asset.name]
        require(
            asset.stat().st_size == expected["bytes"]
            and digest(asset) == expected["sha256"],
            f"Changed {asset.name}",
        )
    sizes[NATIVE] = (weights.stat().st_size, ranker.stat().st_size)
    return sizes
