"""Native CPU inference over the same verified model as the browser."""
import ctypes as c
import os

import numpy as np

import setup_model
from runtime.voice import has_voice
from .build import library_path, build_cpu

MAX_SAMPLES = 256000
ERRORS = {
    -1: "Invalid audio samples",
    -2: "Cannot read the verified model",
    -3: "Transcript too long",
    -4: "The native CPU engine is busy",
    -5: "Invalid token encoding",
}


def segments(pcm):
    """Split by a quiet 100 ms window near the 16 s limit, retaining every sample."""
    while len(pcm) > MAX_SAMPLES:
        # Avoid a tiny final segment when the audio only just exceeds the limit.
        last = min(MAX_SAMPLES, len(pcm) - 8000)
        start = last - 32000
        windows = np.lib.stride_tricks.sliding_window_view(pcm[start:last], 1600)[::320]
        pos = start + 800 + 320 * int(np.einsum("ij,ij->i", windows, windows).argmin())
        yield pcm[:pos]
        pcm = pcm[pos:]
    if len(pcm):
        yield pcm


class CPU:
    def __init__(self):
        model = setup_model.PORTABLE / "Nano.bin"
        if not setup_model.matches(model, setup_model.MANIFEST["files"]["Nano.bin"]):
            raise ValueError("Missing or damaged Nano.bin. Run python setup_model.py.")
        self.path = os.fsencode(model)
        library = library_path()
        if not library.is_file():
            library = build_cpu()
        self.lib = c.CDLL(str(library))
        self.infer = self.lib.pico_scribe_transcribe
        self.infer.argtypes = [
            c.c_char_p, c.POINTER(c.c_float), c.c_size_t, c.c_char_p, c.c_size_t
        ]
        self.infer.restype = c.c_int

    def transcribe_pcm(self, pcm):
        audio = np.ascontiguousarray(pcm, dtype=np.float32)
        if audio.ndim != 1 or len(audio) > 560000 or not np.isfinite(audio).all():
            raise ValueError("Expected finite mono PCM up to 35 seconds")
        words = []
        buf = c.create_string_buffer(8192)
        for chunk in segments(audio):
            if not has_voice(chunk):
                continue
            peak = max(abs(float(chunk.min())), float(chunk.max()))
            if 0 < peak < 0.05:
                chunk = chunk * min(100.0, 0.15 / peak)
            elif peak > 1:
                chunk = chunk / peak
            status = self.infer(self.path, chunk.ctypes.data_as(c.POINTER(c.c_float)),
                                len(chunk), buf, len(buf))
            if status:
                raise RuntimeError(ERRORS.get(status, f"CPU inference failed ({status})"))
            if buf.value:
                words.append(buf.value.decode("utf8"))
        return " ".join(words)

    def close(self):
        self.infer = self.lib = None
