"""Lossless GGUF packaging and CPU inference for the Pico Scribe v1.0.1 SDK."""

import argparse
import ctypes as ct
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "runtime/portable/source"
LIBRARY = (
    ROOT
    / "dist/gguf"
    / ("libpico_gguf.dylib" if sys.platform == "darwin" else "libpico_gguf.so")
)
ARCH = "pico-scribe-nano"
VERSION = "1.1.0-gguf.beta.1"
RAW_BYTES = 312_306_176
DATA_OFFSET = 226_432
GGUF_SHA256 = "a5fbf2ec595f3239abad15f2c34be78a86f2ab18befdb3a35faacae105da6a3f"
RAW_SHA256 = "e04e5a620a9a0221a4cc705612fee4c48c8a457712b6fafc17f7c75d85d5abd9"
BANKS = (
    "frontend.packed",
    "decoder.packed",
    *(f"encoder.blk.{i}.packed" for i in range(24)),
)
MIN_SAMPLES, MAX_SAMPLES = 480, 256_000


def _write_gguf(source: Path, destination: Path) -> None:
    import gguf

    layout = json.loads((SOURCE / "native.json").read_bytes())
    vocab = json.loads((SOURCE / "vocab.json").read_bytes())
    writer = gguf.GGUFWriter(destination, ARCH)
    writer.add_type("model")
    writer.add_name("Pico Scribe")
    writer.add_author("mttcn83")
    writer.add_version(VERSION)
    writer.add_languages(["en"])
    writer.add_description(
        "Pico Scribe v1.0.1 packed CPU weights. The I8 tensors store the original mixed-precision banks byte for byte. Requires the Pico SDK."
    )
    writer.add_license("other")
    writer.add_license_name(
        "Apache-2.0 upstream, CC BY-NC 4.0 on original contributions"
    )
    writer.add_repo_url("https://github.com/mttcn83/pico-scribe")
    writer.add_source_url("https://github.com/mttcn83/pico-scribe/releases/tag/v1.0.1")
    writer.add_base_model_count(1)
    writer.add_base_model_name(0, "Cohere Transcribe 2.0 Nano")
    writer.add_base_model_organization(0, "Cohere Labs")
    writer.add_base_model_repo_url(
        0, "https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano"
    )
    writer.add_string("pico.revision", "d99838e261282b5198596c33d7a106ca66230ff0")
    writer.add_string("pico.source.sha256", RAW_SHA256)
    writer.add_string("pico.layout", "packed-nano-v1")
    writer.add_string(
        "pico.file.native.json",
        json.dumps(layout, sort_keys=True, separators=(",", ":")),
    )
    writer.add_uint32("pico.sample_rate", 16_000)
    writer.add_uint32("pico.min_samples", MIN_SAMPLES)
    writer.add_uint32("pico.max_samples", MAX_SAMPLES)
    writer.add_block_count(24)
    writer.add_vocab_size(len(vocab))
    writer.add_tokenizer_model(ARCH)
    writer.add_token_list(vocab)

    # Every bank in the SDK is 32-byte aligned. This preserves the relative
    # layout, including the decoder's cross-attention region.
    for name, (size, _) in zip(BANKS, layout["blocks"], strict=True):
        if size % 32:
            raise ValueError(f"Unaligned bank {name}")
        writer.add_tensor_info(name, (size,), np.dtype(np.int8), size)
    try:
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        with source.open("rb") as weights:
            for name, (size, digest) in zip(BANKS, layout["blocks"], strict=True):
                data = np.fromfile(weights, dtype=np.int8, count=size)
                if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError(f"Wrong source bytes in {name}")
                writer.write_tensor_data(data)
                del data
            if weights.read(1):
                raise ValueError("Extra bytes after the last encoder bank")
    finally:
        writer.close()


def _identity(file):
    info = os.fstat(file.fileno())
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def verify(path: Path):
    """Pin the entire container before loading native code or parsing metadata."""
    with path.open("rb") as file:
        stamp = _identity(file)
        if stamp[2] != RAW_BYTES + DATA_OFFSET:
            raise ValueError("Incorrect Pico Scribe GGUF size")
        if hashlib.file_digest(
            file, "sha256"
        ).hexdigest() != GGUF_SHA256 or stamp != _identity(file):
            raise ValueError("Pico Scribe GGUF checksum mismatch")
        return stamp


def convert(source: Path, destination: Path) -> None:
    """Write an exact copy of the stable SDK banks in a versioned GGUF file."""
    if destination.exists():
        raise FileExistsError(destination)
    if source.stat().st_size != RAW_BYTES:
        raise ValueError("Expected the v1.0.1 Nano.bin file")
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        result = Path(tmp) / "Pico-Scribe.gguf"
        _write_gguf(source, result)
        verify(result)
        os.link(result, destination)


def _gguf_sdk() -> str:
    from sdk.generate import generate, replace_once

    code = generate()
    # Both absolute seeks and the total size check need the prefix. The SDK's
    # relative seek and reads inside the packed banks remain byte-identical.
    if code.count("fseek(") != 4 or code.count("SEEK_SET") != 2:
        raise ValueError("Review SDK seeking before rebuilding the adapter")
    for old, new in (
        (
            "ftell(file) != PS_MODEL_BYTES",
            "ftell(file) != GGUF_PREFIX + PS_MODEL_BYTES",
        ),
        ("fseek(file, 0, SEEK_SET)", "fseek(file, GGUF_PREFIX, SEEK_SET)"),
        (
            "fseek(file, FRONT_BYTES + decoder_bytes(), SEEK_SET)",
            "fseek(file, GGUF_PREFIX + FRONT_BYTES + decoder_bytes(), SEEK_SET)",
        ),
        # Use the verified, already-open file descriptor, even if its original
        # name is replaced while inference is running. C owns the duplicate.
        (
            "int pico_scribe_transcribe(const char *model_path,",
            "PICO_SCRIBE_API int pico_gguf_transcribe(int model_fd,",
        ),
        ("!model_path || !*model_path", "model_fd < 0"),
        (
            'FILE *file = fopen(model_path, "rb");',
            """int copy_fd = dup(model_fd);
    FILE *file = copy_fd < 0 ? NULL : fdopen(copy_fd, "rb");
    if (!file && copy_fd >= 0) close(copy_fd);""",
        ),
    ):
        code = replace_once(code, old, new)
    return (
        f"#define _POSIX_C_SOURCE 200809L\n#include <unistd.h>\n#define GGUF_PREFIX {DATA_OFFSET}L\n"
        + code
    )


def _compile(source: str, destination: Path) -> None:
    if os.name != "posix" or sys.byteorder != "little":
        raise RuntimeError("This SDK build requires a little-endian POSIX host")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        c_file = Path(tmp) / "pico.c"
        c_file.write_text(source, encoding="utf-8")
        lib = Path(tmp) / destination.name
        subprocess.run(
            [
                os.environ.get("CC", "cc"),
                "-std=c11",
                "-O3",
                "-fno-strict-aliasing",
                "-ffp-contract=off",
                "-fno-math-errno",
                "-fPIC",
                "-dynamiclib" if sys.platform == "darwin" else "-shared",
                "-I",
                str(ROOT / "sdk"),
                str(c_file),
                "-lm",
                "-o",
                str(lib),
            ],
            check=True,
        )
        lib.replace(destination)


def build() -> None:
    """Compile the pinned checkout's portable C engine with GGUF offsets."""
    _compile(_gguf_sdk(), LIBRARY)


class Pico:
    """English CPU decoder for the verified Pico Scribe GGUF beta."""

    def __init__(self, model_path: Path):
        self.path = Path(model_path).resolve(strict=True)
        self._stamp = verify(self.path)
        if not LIBRARY.is_file():
            raise RuntimeError(
                "Build the CPU adapter with python -m gguf_asr.nano build"
            )
        self._run = ct.CDLL(str(LIBRARY)).pico_gguf_transcribe
        self._run.argtypes = [
            ct.c_int,
            ct.POINTER(ct.c_float),
            ct.c_size_t,
            ct.c_char_p,
            ct.c_size_t,
        ]
        self._run.restype = ct.c_int

    def transcribe(self, audio: np.ndarray) -> str:
        """Accept one mono 16 kHz float32 clip, 480–256000 samples, in [-1, 1]."""
        if (
            not isinstance(audio, np.ndarray)
            or audio.ndim != 1
            or audio.dtype != np.float32
            or not MIN_SAMPLES <= audio.size <= MAX_SAMPLES
        ):
            raise ValueError("Expected 480–256000 mono float32 samples at 16 kHz")
        samples = np.ascontiguousarray(audio)
        out = ct.create_string_buffer(8192)
        with self.path.open("rb") as file:
            if _identity(file) != self._stamp:
                raise ValueError("Model changed after verification")
            status = self._run(
                file.fileno(),
                samples.ctypes.data_as(ct.POINTER(ct.c_float)),
                samples.size,
                out,
                len(out),
            )
            if _identity(file) != self._stamp:
                raise ValueError("Model changed during transcription")
        if status == -1:
            raise ValueError("Audio samples must be finite and in [-1, 1]")
        if status == -4:
            raise RuntimeError("Pico SDK is busy. Transcribe one clip at a time.")
        if status:
            raise RuntimeError(f"Pico SDK returned {status}")
        return out.value.decode("utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build", help="Compile the CPU adapter")
    pack = commands.add_parser("convert", help="Package the v1.0.1 Nano.bin weights")
    pack.add_argument("source", type=Path)
    pack.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        build()
        print(LIBRARY.name)
    else:
        convert(args.source, args.output)
        print(GGUF_SHA256, args.output.name, args.output.stat().st_size)
