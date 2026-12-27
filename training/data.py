"""Local English speech manifests, split checks, sampling and acoustic augmentation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path, PureWindowsPath
import random

import numpy as np
from scipy.signal import lfilter
import soundfile as sf
import soxr

from .layout import digest, file_hash, require

RATE = 16_000
POOLS = ("main", "auxiliary", "dialogue")


def read_audio(path):
    with sf.SoundFile(path, mode="r") as stream:
        sr = stream.samplerate
        require(stream.format in ("WAV", "WAVEX", "FLAC"), "Expected WAV or FLAC")
        require(8000 <= sr <= 192000 and stream.channels in (1, 2),
                "Expected mono or stereo audio at 8 to 192 kHz")
        require(sr <= stream.frames <= 21 * sr, "Expected 1 to 21 seconds of audio")
        audio = stream.read(dtype="float32", always_2d=True)
        require(len(audio) == stream.frames, "Short audio read")
    require(np.isfinite(audio).all() and np.max(np.abs(audio)) <= 1.0,
            "Audio samples must be finite and in [-1,1]")
    x = audio.mean(axis=1) if audio.shape[1] == 2 else audio[:, 0]
    if sr != RATE:
        x = soxr.resample(x, sr, RATE, quality="HQ")
    require(np.isfinite(x).all() and float(np.ptp(x)) > 1e-6, "No signal after downmix")
    return np.clip(x, -1, 1).astype("<f4", copy=False)


@dataclass(frozen=True)
class Example:
    id: str
    speaker: str | None
    text: str
    duration: float
    path: Path
    pool: str
    pcm_sha256: str
    verified_cut: bool = False
    parent_id: str | None = None

    def load(self):
        x = read_audio(self.path)
        require(digest(x.tobytes()) == self.pcm_sha256, f"Audio changed after audit: {self.id}")
        return x


def cut_metadata(data, uid, speaker, held_out):
    """Only an explicit training annotation enables extra onset supervision."""
    require(speaker is not None, "--anchor-body requires speaker IDs on both splits")
    marked = data.get("verified_cut", False)
    require(type(marked) is bool, "verified_cut must be a JSON boolean")
    require(not (held_out and marked), "verified_cut is a training-only marker")
    parent = data.get("parent_id")
    if marked or parent is not None:
        require(isinstance(parent, str) and parent.strip() and parent.strip() != uid,
                "Supply a distinct, nonempty parent_id for the source recording")
        parent = parent.strip()
    return marked, parent


def read_manifest(path, *, held_out=False, anchor_body=False):
    path = Path(path).resolve(strict=True)
    ids, hashes, rows = set(), set(), []
    allowed = ("validation", "dev", "test") if held_out else ("train",)
    with path.open(encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                require(isinstance(data, dict), "Expected a JSON object")
                require(data.get("split") in allowed, f"split must be one of {allowed}")
                uid, file, text = data["id"], data["audio"], data["text"]
                for field in (uid, file, text):
                    require(isinstance(field, str) and field.strip(),
                            "id, audio and text must be nonempty strings")
                uid = uid.strip()
                require(uid not in ids, "Duplicate id")
                require("<|" not in text and "|>" not in text and "\x00" not in text,
                        "Supply plain text without special tokens")
                pool = data.get("pool", "main")
                require(pool in POOLS, f"pool must be one of {POOLS}")
                speaker = data.get("speaker")
                if speaker is not None:
                    require(isinstance(speaker, str) and speaker.strip(), "Invalid speaker")
                    speaker = speaker.strip()
                marked, parent = (cut_metadata(data, uid, speaker, held_out)
                                  if anchor_body else (False, None))
                require("\\" not in file and not PureWindowsPath(file).drive
                        and not Path(file).is_absolute() and ".." not in Path(file).parts,
                        "Use a relative audio path within the manifest folder")
                audio = (path.parent / file).resolve(strict=True)
                require(audio.is_relative_to(path.parent) and audio.is_file(),
                        "Audio must be a file within the manifest folder")
                x = read_audio(audio)
                pcm_hash = digest(x.tobytes())
                require(pcm_hash not in hashes, "Duplicate audio")
                ids.add(uid)
                hashes.add(pcm_hash)
                rows.append(Example(uid, speaker, text.strip(), len(x)/RATE, audio, pool,
                                    pcm_hash, marked, parent))
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                raise ValueError(f"{path.name} line {i}: {exc}") from exc
    require(rows, f"Empty manifest: {path.name}")
    return rows


def summary(path, rows):
    return {
        "manifest_sha256": file_hash(path),
        "pcm_sequence_sha256": digest(b"".join(bytes.fromhex(r.pcm_sha256) for r in rows)),
        "clips": len(rows),
        "hours": round(sum(x.duration for x in rows) / 3600, 5),
        "pools": dict(Counter(x.pool for x in rows)),
        "known_speakers": len({x.speaker for x in rows if x.speaker}),
        "clips_without_speaker": sum(x.speaker is None for x in rows),
    }


def audit(data, held_out=None, *, anchor_body=False):
    require(not anchor_body or held_out is not None, "--anchor-body requires --held-out")
    rows = read_manifest(data, anchor_body=anchor_body)
    pools = {r.pool for r in rows}
    require("main" in pools, "Include at least one main example")
    require("dialogue" not in pools or "auxiliary" in pools,
            "Dialogue sampling also requires auxiliary examples")
    report = {"train": summary(data, rows), "held_out": None}
    if held_out is not None:
        validation = read_manifest(held_out, held_out=True, anchor_body=anchor_body)
        for attr in ("id", "pcm_sha256", "speaker"):
            known = {getattr(x, attr) for x in rows} - {None}
            require(known.isdisjoint(getattr(x, attr) for x in validation),
                    f"Overlap between train and held-out {attr}")
        report["held_out"] = summary(held_out, validation)
        if anchor_body:
            cuts = [r for r in rows if r.verified_cut]
            require(cuts, "--anchor-body needs at least one verified_cut training row")
            require({r.parent_id for r in cuts}.isdisjoint(r.id for r in rows),
                    "Remove the original recording of a training cut")
            train_ids = {key for r in rows for key in (r.id, r.parent_id) if key}
            held_ids = {key for r in validation for key in (r.id, r.parent_id) if key}
            require(train_ids.isdisjoint(held_ids), "A source recording crosses splits")
            report["train"]["verified_cuts"] = len(cuts)
    return rows, report


def take(pool, count):
    epochs, rest = divmod(round(count), len(pool))
    return pool * epochs + pool[:rest]


def batches(rows, args):
    main = [r for r in rows if r.pool == "main"]
    mix = [r for r in rows if r.pool == "auxiliary"]
    talk = [r for r in rows if r.pool == "dialogue"]
    fraction = args.aux_fraction
    if talk:
        require(0 < args.dialog_fraction < fraction,
                "dialog-fraction must be positive and smaller than aux-fraction")
        random.Random(args.random_seed + 19).shuffle(talk)
        n = round(len(mix) * args.dialog_fraction / (fraction - args.dialog_fraction))
        require(n > 0, "Too few auxiliary examples for requested dialogue fraction")
        mix += take(talk, n)
    rng = random.Random(args.random_seed)
    while True:
        rng.shuffle(main)
        if mix:
            rng.shuffle(mix)
            total = max(len(main) / (1 - fraction), len(mix) / fraction)
            selected = take(main, total * (1 - fraction)) + take(mix, total * fraction)
        else:
            selected = main
        yield from groups(selected, rng.randrange(1 << 31), args.max_batch, args.batch_seconds)


def augment(x, seed):
    """Mildly vary room, microphone, pace, gain and acoustic background."""
    rng = np.random.default_rng(seed)
    if rng.random() < 0.22:
        sr = int(16000 * rng.uniform(0.92, 1.08))
        x = soxr.resample(x, sr, 16000, quality="LQ")
    if rng.random() < 0.58:
        source = x.copy()
        for j in range(int(rng.integers(2, 7))):
            t = int(rng.uniform(0.006, 0.104) * 16000)
            x[t:] += source[:-t] * (
                rng.choice([-1, 1]) * rng.uniform(0.10, 0.37) * np.exp(-t / 1200)
            )
    if rng.random() < 0.44:
        c = np.float32(rng.uniform(0.12, 0.71))
        if rng.random() < 0.55:
            x = lfilter(np.array([1 - c], np.float32), np.array([1, -c], np.float32), x)
        else:
            x[1:] -= x[:-1] * c
    rms = float(np.sqrt(np.mean(x * x)))
    if rng.random() < 0.73:
        noise = rng.standard_normal(len(x), dtype=np.float32)
        if rng.random() < 0.61:
            c = np.float32(rng.uniform(0.7, 0.985))
            noise = lfilter(
                np.ones(1, np.float32), np.array([1, -c], np.float32), noise
            )
        noise *= (
            rms
            * 10 ** (-rng.uniform(7.0, 27.0) / 20)
            / max(1e-8, float(np.sqrt(np.mean(noise * noise))))
        )
        x += noise
    if rng.random() < 0.35:
        # Preserve the entire utterance and ground truth. Extra head and tail silence
        # model a push-to-talk button and the endpoint detector's retained context.
        x = np.pad(x, (int(rng.integers(0, 6200)), int(rng.integers(0, 8100))))
    peak = max(float(np.max(np.abs(x))), 1e-5)
    level = float(10 ** rng.uniform(-0.87, 0.10))
    x *= level / peak
    return x.clip(-1, 1).astype(np.float32, copy=False)


def groups(examples, seed, cap, max_audio):
    rng = random.Random(seed)
    ordered = sorted(examples, key=lambda x: x.duration * rng.uniform(0.97, 1.03))
    batches = []
    batch = []
    for row in ordered:
        if batch and (len(batch) == cap or (len(batch) + 1) * row.duration > max_audio):
            batches.append(batch)
            batch = []
        batch.append(row)
    if batch:
        batches.append(batch)
    rng.shuffle(batches)
    return batches
