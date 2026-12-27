"""Single-file English Nano runtime."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from engine import Engine
from ranker import open_ranker
from voice import has_voice, level_step

root = Path(__file__).resolve().parent


class TextDecoder:
    """Decode the fixed English vocabulary without loading a training tokenizer."""

    def __init__(self):
        raw = (root / "portable/source/vocab.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != "288efaba1a360959f6f8ed5305931ecc07859c4aaf5b0daaa134fe9fe1e600fd":
            raise ValueError("Unexpected decoder vocabulary")
        self.pieces = json.loads(raw)

    def decode(self, ids, *, skip_special_tokens=True):
        if not skip_special_tokens:
            raise ValueError("Transcription only supports speech tokens")
        out = []
        run = bytearray()

        def flush():
            try:
                out.append(run.decode("utf-8"))
            except UnicodeDecodeError:
                # The upstream ByteFallback decoder replaces the entire invalid run.
                out.append("\ufffd" * len(run))
            run.clear()

        for token in ids:
            if token < 0:
                raise ValueError("Invalid token ID")
            if token < 255 or token >= len(self.pieces):
                continue
            if token < 511:
                run.append(token - 255)
                continue
            if run:
                flush()
            out.append(self.pieces[token])
        if run:
            flush()
        return "".join(out).removeprefix(" ")


def downmix(audio):
    """Avoid erasing speech captured with a reversed stereo channel."""
    mono = audio.mean(axis=1)
    if audio.shape[1] == 2:
        power = np.einsum("ij,ij->j", audio, audio, dtype=np.float64)
        mixed = np.einsum("i,i->", mono, mono, dtype=np.float64)
        if 40 * mixed < power.sum():
            return audio[:, int(power.argmax())].copy()
    return mono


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
                audio = downmix(audio)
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
        self.tokenizer = TextDecoder()
        self.ranker = open_ranker()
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
        audio = level_step(audio)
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
