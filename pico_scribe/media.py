"""Read local recordings without buffering an entire video in memory."""
from pathlib import Path
import shutil
import subprocess

import numpy as np

# Restrict FFmpeg to local, single-file media. Never accept playlists or URLs.
VIDEO = {".mp4", ".m4v", ".mov", ".mkv", ".webm", ".m4a", ".aac", ".3gp", ".mka"}
FORMATS = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,aac,ogg"


def audio_chunks(path):
    from ._generated import nano

    path = Path(path)
    if path.suffix.lower() not in VIDEO:
        yield from nano.audio_chunks(path)
        return
    if not path.is_file():
        raise ValueError("Expected a local media file")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ValueError("Install FFmpeg to read this file, or export it as WAV or FLAC.")
    args = [
        ffmpeg, "-nostdin", "-v", "error", "-xerror", "-protocol_whitelist", "file",
        "-format_whitelist", FORMATS, "-threads", "1", "-i", str(path.absolute()),
        "-map", "0:a:0", "-vn", "-sn", "-dn", "-af", "aresample=16000:async=1:first_pts=0",
        "-ac", "1", "-f", "f32le", "pipe:1",
    ]
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as process:
        try:
            pending = np.empty(0, dtype=np.float32)
            while raw := process.stdout.read(160000 * 4):
                if len(raw) % 4:
                    raise ValueError("Incomplete audio frame")
                pending = np.concatenate((pending, np.frombuffer(raw, dtype="<f4")))
                while len(pending) > 560000:
                    # Match the quiet-window cuts used for regular audio files.
                    windows = np.lib.stride_tricks.sliding_window_view(
                        pending[480000:560000], 1600
                    )[::320]
                    stop = 480800 + 320 * int((windows * windows).mean(axis=-1).argmin())
                    yield pending[:stop]
                    pending = pending[stop:]
            if process.wait() or not pending.size:
                raise ValueError("FFmpeg could not decode the first audio track")
            yield pending
        finally:
            if process.poll() is None:
                process.kill()
