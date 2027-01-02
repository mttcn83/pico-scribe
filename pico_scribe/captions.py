"""Speech-span timing at 16 kHz. No word-level alignment or guessed word times."""
from contextlib import closing
from dataclasses import asdict, dataclass
import errno
import html
import os
import shutil
import json
from pathlib import Path
import tempfile
import textwrap

import numpy as np

from .media import RATE, Selection, audio_chunks

FRAME = 320
LIMIT = 8 * RATE


@dataclass(frozen=True)
class Segment:
    start_ms: int
    end_ms: int
    text: str


def _regions(samples):
    """Find pauses in one bounded audio block and leave 120 ms of context."""
    if not np.isfinite(samples).all():
        raise ValueError("Non-finite audio samples")
    frames = np.pad(samples, (0, -len(samples) % FRAME)).reshape(-1, FRAME)
    power = np.mean(frames * frames, axis=1)
    # Keep soft speech after a loud phrase. The recognizer still applies VAD.
    active = np.flatnonzero(power > max(1e-9, float(np.percentile(power, 95)) * 1e-4))
    if not len(active):
        return
    for run in np.split(active, np.flatnonzero(np.diff(active) > 22) + 1):
        first = max(0, int(run[0]) - 6)
        last = min(len(frames), int(run[-1]) + 7)
        while (last - first) * FRAME > LIMIT:
            # Prefer a sustained low-energy cut over a single quiet frame.
            end = min(first + LIMIT // FRAME, last - 50)
            start = first + 4 * RATE // FRAME
            quiet = np.convolve(power[start:end], np.ones(5), mode="valid")
            cut = start + int(quiet.argmin()) + 2
            yield first * FRAME, cut * FRAME
            first = cut
        yield first * FRAME, min(len(samples), last * FRAME)


def segments(asr, path, *, start=0, end=None, audio_track=1):
    selection = Selection.from_seconds(start, end, audio_track)
    offset = selection.start_ms * 16
    with closing(audio_chunks(path, selection)) as blocks:
        for pcm in blocks:
            for start, end in _regions(pcm):
                text = " ".join(asr.transcribe_pcm(pcm[start:end]).split())
                if text:
                    yield Segment((offset + start) // 16, (offset + end) // 16, text)
            offset += len(pcm)


def _time(ms, sep):
    seconds, fraction = divmod(ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}{sep}{fraction:03}"


def write(cues, stream, kind):
    """Serialize one pass, including long recordings and empty transcripts."""
    if kind not in ("srt", "vtt", "json"):
        raise ValueError("Expected srt, vtt or json")
    if kind == "vtt":
        stream.write("WEBVTT\n\n")
    if kind == "json":
        stream.write("[")
    end = 0
    for i, cue in enumerate(cues, 1):
        if not end <= cue.start_ms < cue.end_ms:
            raise ValueError("Invalid or overlapping caption")
        end = cue.end_ms
        if kind == "json":
            if i > 1:
                stream.write(",")
            stream.write(json.dumps(asdict(cue), ensure_ascii=False))
            continue
        sep = "," if kind == "srt" else "."
        if kind == "srt":
            stream.write(f"{i}\n")
        stream.write(f"{_time(cue.start_ms, sep)} --> {_time(end, sep)}\n")
        lines = textwrap.fill(cue.text, width=42, break_long_words=False, break_on_hyphens=False)
        stream.write(html.escape(lines, quote=False) + "\n\n")
    if kind == "json":
        stream.write("]\n")


def save(path, cues, kind):
    """Finish decoding before exposing output. Never overwrite an existing file."""
    path = Path(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        staged = Path(scratch) / "captions"
        with staged.open("w", encoding="utf8", newline="\n") as stream:
            write(cues, stream, kind)
        for i in range(1, 10001):
            suffix = "" if i == 1 else f"-{i}"
            dest = path.with_name(f"{path.stem}.nano{suffix}.{kind}")
            try:
                os.link(staged, dest)
                return dest
            except FileExistsError:
                continue
            except OSError as exc:
                if exc.errno not in (errno.EPERM, errno.ENOTSUP, errno.ENOSYS):
                    raise
                # Removable media can lack hard links. Reserve the name exclusively.
                try:
                    target = dest.open("xb")
                except FileExistsError:
                    continue
                try:
                    with target, staged.open("rb") as source:
                        shutil.copyfileobj(source, target)
                except BaseException:
                    dest.unlink(missing_ok=True)
                    raise
                return dest
    raise FileExistsError("Too many caption files")
