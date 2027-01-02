"""Single native desktop entry point for Pico Scribe."""
from contextlib import closing
import ctypes
import os
from pathlib import Path
import sys
from threading import get_ident


def studio_asset(path):
    """Describe native memory correctly on the local server across platforms."""
    data = path.read_bytes()
    if path.name == "app.js":
        return data.replace(b"Windows server working set", b"Local server resident memory")
    if path.name == "index.html":
        return data.replace(b"The Windows launcher", b"The desktop launcher")
    return data


def resident_bytes():
    """Return current process RSS when available, never the peak or model size."""
    if sys.platform == "linux":
        try:
            pages = int(Path("/proc/self/statm").read_text().split()[1])
            return pages * os.sysconf("SC_PAGE_SIZE")
        except (IndexError, OSError, ValueError):
            return None
    try:
        import psutil
        return psutil.Process().memory_info().rss
    except (ImportError, OSError):
        return None


class CUDAUnavailable(RuntimeError):
    """Failure initializing the native GPU path."""


def _driver():
    try:
        if sys.platform == "win32":
            return ctypes.WinDLL("nvcuda.dll")
        return ctypes.CDLL("libcuda.so.1")
    except OSError as exc:
        raise CUDAUnavailable("CUDA driver not found") from exc


def _select():
    import setup_model
    if not (Path(__file__).parent / "_generated/nano.py").is_file():
        raise RuntimeError("Run python setup_model.py before the first launch.")
    from ._generated import nano

    ranker = setup_model.RUNTIME / "ranker.bin"
    if sys.platform in ("linux", "win32") and ranker.is_file():
        if not setup_model.matches(ranker, setup_model.MANIFEST["files"]["ranker.bin"]):
            raise ValueError("Damaged ranker.bin. Check the stable v1.0.1 release files.")
        try:
            return "cuda", nano.Transcriber()
        except CUDAUnavailable as exc:
            # Fall back only at startup. Never turn a corrupt model or an
            # interrupted inference into a second, different transcription.
            print(f"CUDA unavailable ({exc}). Using native CPU.", file=sys.stderr)
    from .cpu import CPU
    return "cpu", CPU()


class Transcriber:
    """Reuse one instance on its creating thread for a batch of recordings."""

    def __init__(self):
        self._thread = get_ident()
        self.backend, self._engine = _select()

    def _check_thread(self):
        if get_ident() != self._thread:
            raise RuntimeError("Use this transcriber on the thread that created it")

    def __call__(self, path, *, start=0, end=None, audio_track=1):
        self._check_thread()
        from .media import Selection, audio_chunks

        selection = Selection.from_seconds(start, end, audio_track)
        with closing(audio_chunks(path, selection)) as blocks:
            parts = (self.transcribe_pcm(audio) for audio in blocks)
            return " ".join(text for text in parts if text)

    def segments(self, path, *, start=0, end=None, audio_track=1):
        """Yield timed speech segments. Keep this instance open during iteration."""
        from .captions import segments
        self._check_thread()
        if self._engine is None:
            raise RuntimeError("This transcriber is closed")
        return segments(self, path, start=start, end=end, audio_track=audio_track)

    def transcribe_pcm(self, pcm):
        self._check_thread()
        if self._engine is None:
            raise RuntimeError("This transcriber is closed")
        return self._engine.transcribe_pcm(pcm)

    def close(self):
        if self._engine is not None:
            self._check_thread()
            self._engine.close()
            self._engine = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
