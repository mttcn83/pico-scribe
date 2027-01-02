"""Read local recordings without buffering an entire video in memory."""
from contextlib import closing
from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
import subprocess

import numpy as np

# Restrict FFmpeg to local, single-file media. Never accept playlists or URLs.
VIDEO = {".mp4", ".m4v", ".mov", ".mkv", ".webm", ".m4a", ".aac", ".3gp", ".mka"}
FORMATS = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,aac,ogg"
RATE = 16000


def _milliseconds(seconds):
    if (isinstance(seconds, bool) or not isinstance(seconds, (int, float))
            or not 0 <= seconds < 2**31 or not math.isfinite(seconds)):
        raise ValueError("Expected a finite, nonnegative time in seconds below 2^31")
    return round(seconds * 1000)


@dataclass(frozen=True)
class Selection:
    start_ms: int
    end_ms: int | None
    track: int

    @classmethod
    def from_seconds(cls, start=0, end=None, audio_track=1):
        first = _milliseconds(start)
        last = None if end is None else _milliseconds(end)
        if last is not None and last <= first:
            raise ValueError("End must follow start by at least one millisecond")
        if type(audio_track) is not int or not 1 <= audio_track < 2**31:
            raise ValueError("Audio tracks are numbered from 1")
        return cls(first, last, audio_track)


def _input(path, tool):
    if not path.is_file():
        raise ValueError("Expected a local media file")
    binary = shutil.which(tool)
    if not binary:
        raise ValueError(f"Install FFmpeg ({tool}) to read this file, or export it as WAV or FLAC.")
    return [binary, "-v", "error", "-protocol_whitelist", "file", "-format_whitelist", FORMATS]


def audio_tracks(path):
    """List audio streams in the same one-based order used for transcription."""
    path = Path(path)
    if path.suffix.lower() not in VIDEO:
        import soundfile as sf

        with sf.SoundFile(path) as stream:
            return [dict(track=1, codec=stream.subtype, channels=stream.channels, language=None)]
    args = _input(path, "ffprobe") + [
        "-select_streams", "a", "-show_entries", "stream=channels,codec_name:stream_tags=language",
        "-of", "json", "-i", str(path.absolute()),
    ]
    result = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if result.returncode:
        raise ValueError("FFprobe could not read the media file")
    streams = json.loads(result.stdout).get("streams", [])
    if not streams:
        raise ValueError("No audio tracks in this file")
    return [dict(track=i, codec=s.get("codec_name"), channels=s.get("channels"),
                 language=s.get("tags", {}).get("language")) for i, s in enumerate(streams, 1)]


def _file_blocks(path, selection):
    import soundfile as sf

    with sf.SoundFile(path) as stream:
        sr = stream.samplerate
        first = round(selection.start_ms * sr / 1000)
        stop = len(stream)
        if selection.end_ms is not None:
            stop = min(stop, round(selection.end_ms * sr / 1000))
        if first >= stop:
            raise ValueError("No audio in the requested time range")
        stream.seek(first)
        remaining = stop - first
        resampler = None
        if sr != RATE:
            import soxr

            resampler = soxr.ResampleStream(sr, RATE, 1)
        while remaining:
            chunk = stream.read(min(remaining, 10 * sr), dtype="float32")
            if not len(chunk):
                raise ValueError("Unexpected end of audio")
            remaining -= len(chunk)
            if chunk.ndim == 2:
                chunk = chunk.mean(axis=1)
            if resampler:
                chunk = resampler.resample_chunk(chunk, last=not remaining)
            yield chunk


def _media_blocks(path, selection):
    args = _input(path, "ffmpeg") + ["-nostdin", "-xerror", "-threads", "1"]
    if selection.start_ms:
        args += ["-ss", f"{selection.start_ms}ms"]
    args += ["-i", str(path.absolute()), "-map", f"0:a:{selection.track - 1}", "-vn", "-sn", "-dn"]
    if selection.end_ms is not None:
        args += ["-t", f"{selection.end_ms - selection.start_ms}ms"]
    args += ["-af", "aresample=16000:async=1:first_pts=0", "-ac", "1", "-f", "f32le", "pipe:1"]
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as process:
        try:
            while raw := process.stdout.read(160000 * 4):
                if len(raw) % 4:
                    raise ValueError("Incomplete audio frame")
                yield np.frombuffer(raw, dtype="<f4")
            if process.wait():
                raise ValueError(f"FFmpeg could not decode audio track {selection.track}")
        finally:
            if process.poll() is None:
                process.kill()


def audio_chunks(path, selection=Selection.from_seconds()):
    from ._generated import nano

    path = Path(path)
    if path.suffix.lower() in VIDEO:
        blocks = _media_blocks(path, selection)
    elif selection.track != 1:
        raise ValueError("This audio format has only one selectable track")
    elif selection.start_ms == 0 and selection.end_ms is None:
        yield from nano.audio_chunks(path)
        return
    else:
        blocks = _file_blocks(path, selection)

    with closing(blocks):
        pending = np.empty(0, dtype=np.float32)
        for block in blocks:
            pending = np.concatenate((pending, block))
            while len(pending) > 560000:
                # Match the quiet-window cuts used for regular audio files.
                windows = np.lib.stride_tricks.sliding_window_view(
                    pending[480000:560000], 1600
                )[::320]
                stop = 480800 + 320 * int((windows * windows).mean(axis=-1).argmin())
                yield pending[:stop]
                pending = pending[stop:]
        if not pending.size:
            raise ValueError("No audio in the requested time range")
        yield pending
