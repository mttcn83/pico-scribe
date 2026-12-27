"""Single-file English Nano runtime."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from engine import Engine
from ranker import Ranker
from voice import has_voice
from tokenizers import Tokenizer

root = Path(__file__).resolve().parent


def audio_chunks(path):
    """Bound the native audio working set even for hours of stereo recordings."""

    with sf.SoundFile(path) as stream:
        if not len(stream):
            raise ValueError("Empty audio file")
        sr = stream.samplerate
        resampler = None
        if sr != 16000:
            import soxr

            resampler = soxr.ResampleStream(sr, 16000, 1)
        pending = np.empty(0, dtype=np.float32)
        while True:
            audio = stream.read(10 * sr, dtype="float32")
            if not len(audio):
                break
            last = stream.tell() >= len(stream)
            if audio.ndim == 2:
                audio = audio.mean(axis=1)
            if resampler:
                audio = resampler.resample_chunk(audio, last=last)
            pending = np.concatenate((pending, audio)) if pending.size else audio
            while pending.size > 560000:
                windows = np.lib.stride_tricks.sliding_window_view(
                    pending[480000:560000], 1600
                )[::320]
                energy = (windows * windows).mean(axis=-1)
                stop = 480800 + 320 * int(energy.argmin())
                yield pending[:stop]
                pending = pending[stop:]
            if last:
                break
        if pending.size:
            yield pending


class Transcriber:
    def __init__(self):
        self.tokenizer = Tokenizer.from_file(str(root / "metadata/tokenizer.json"))
        self.ranker = Ranker()
        try:
            self.base = Engine()
        except BaseException:
            self.ranker.close()
            raise

    def __call__(self, path):
        if not self.base.g.ctx:
            raise RuntimeError("This transcriber is closed")
        texts = []
        for audio in audio_chunks(path):
            text = self.transcribe_pcm(audio)
            if text:
                texts.append(text)
        return " ".join(texts).strip()

    def transcribe_pcm(self, audio):
        """Decode up to 35 seconds of mono 16 kHz float32 audio."""
        if not self.base.g.ctx:
            raise RuntimeError("This transcriber is closed")
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        if audio.ndim != 1 or len(audio) > 560000 or not np.isfinite(audio).all():
            raise ValueError("Expected finite mono PCM up to 35 seconds")
        if not has_voice(audio):
            return ""
        # The feature extractor applies a fixed dither and log floor. Bring
        # very quiet speech above them, after VAD, without changing the take.
        peak = max(abs(float(audio.min())), float(audio.max()))
        if 0 < peak < 0.05:
            audio = audio * min(100.0, 0.15 / peak)
        options = self.base.transcribe(audio, self.tokenizer)
        return self.ranker.choose(options) if options else ""

    def close(self):
        self.base.close()
        self.ranker.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def save(path, text):
    for i in range(1, 10001):
        suffix = "" if i == 1 else f"-{i}"
        dest = path.with_name(f"{path.stem}.nano{suffix}.txt")
        try:
            with dest.open("x", encoding="utf8") as f:
                f.write(text + "\n")
            return dest
        except FileExistsError:
            continue
    raise FileExistsError("Too many transcript files")


def main():
    ap = argparse.ArgumentParser(description="Transcribe English audio locally")
    ap.add_argument("files", nargs="+", type=Path)
    args = ap.parse_args()
    failed = False
    with Transcriber() as engine:
        for path in args.files:
            try:
                text = engine(path)
                print(text, flush=True)
                print("Saved", save(path, text), flush=True)
            except (OSError, ValueError, sf.LibsndfileError) as exc:
                print(path, exc, file=sys.stderr)
                failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
