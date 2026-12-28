"""Transcribe a recording offline with a verified Pico Scribe GGUF."""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

RATE = 16000
LIMIT = 16 * RATE
MIN = 480


def clips(path):
    """Join channels and preserve resampler state across bounded reads."""
    with sf.SoundFile(path) as src:
        if (
            not len(src)
            or not 1 <= src.channels <= 32
            or not 8000 <= src.samplerate <= 384000
        ):
            raise ValueError("Expected a nonempty recording at 8–384 kHz")
        convert = (
            None
            if src.samplerate == RATE
            else soxr.ResampleStream(src.samplerate, RATE, 1)
        )
        buf = np.empty(0, dtype=np.float32)
        while src.tell() < len(src):
            x = src.read(8 * src.samplerate, dtype="float32", always_2d=True).mean(1)
            if not len(x) or not np.isfinite(x).all():
                raise ValueError("Truncated audio or non-finite samples")
            if convert is not None:
                x = convert.resample_chunk(x, last=src.tell() == len(src))
            buf = np.concatenate([buf, np.clip(x, -1, 1)])
            while len(buf) > LIMIT:
                # The quietest 60 ms window in the final two seconds.
                region = buf[LIMIT - 2 * RATE : LIMIT]
                frames = np.lib.stride_tricks.sliding_window_view(region, 960)[::320]
                at = (
                    LIMIT
                    - 2 * RATE
                    + int(np.argmin(np.mean(frames * frames, axis=1))) * 320
                    + 480
                )
                yield buf[:at]
                buf = buf[at:]
        if len(buf) < MIN:
            raise ValueError("Audio is shorter than 30 ms")
        yield buf


def build():
    from .nano import build as compile_nano

    compile_nano()
    info = Path("/proc/cpuinfo")
    if not info.is_file() or "avx_vnni" not in info.read_text().split():
        print("Large will use the portable CPU implementation.")
        return
    src = Path(__file__).resolve().parent
    dest = src.parent / "dist/gguf/liblarge.so"
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        lib = Path(tmp) / dest.name
        subprocess.run(
            [
                os.environ.get("CXX", "g++"),
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                "-fopenmp",
                "-mavx2",
                "-mavxvnni",
                str(src / "vnni.cpp"),
                "-o",
                str(lib),
            ],
            check=True,
        )
        lib.replace(dest)
    print("Built the Large CPU library with AVX-VNNI.")


def load(path):
    # Read only the length before the runtime verifies the complete pinned digest.
    if path.stat().st_size == 312532608:
        from .nano import Pico

        return Pico(path)
    if path.stat().st_size != 2137798048:
        raise ValueError("Unrecognized model length. Verify SHA256SUMS.")
    import torch

    from .large import Large

    torch.set_num_threads(min(6, torch.get_num_threads()))
    return Large(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_subparsers(dest="action", required=True)
    action.add_parser("build", help="Build the Pico CPU libraries")
    run = action.add_parser("transcribe", help="Print the English transcript")
    run.add_argument("model", type=Path)
    run.add_argument("recording", type=Path)
    args = parser.parse_args()
    if args.action == "build":
        build()
        return
    model = load(args.model)
    for chunk in clips(args.recording):
        if np.any(chunk):
            line = model.transcribe(chunk)
            if line.strip():
                print(line.strip(), flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
