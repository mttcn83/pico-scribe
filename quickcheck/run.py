"""Windows release kit. Run from the extracted files directory."""
import ctypes as c
from datetime import datetime
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

from benchmarks.__main__ import hardware, measure
from benchmarks.metrics import aggregate, header, latency, normalized
from benchmarks.protocol import NATIVE, ROOT, digest, read, require, verify_audio, write
import setup_model

DATA = ROOT / "recordings"
MODEL = ROOT / "runtime/portable/Nano.bin"
SDK_SHA = "714251ca56753d7639672cd5b5dd7274f9850ee43b656533a92bc1c461f7430f"
CLIPS = ("1320-122617-0027", "260-123288-0006", "8280-266249-0017")


def preflight(kind):
    require(sys.platform == "win32" and platform.machine().lower() == "amd64",
            "This kit needs Windows x64. Other devices can use the online Studio.")
    if kind == "cpu":
        return
    message = ("This GPU test needs an NVIDIA GPU with compute capability 12.0 "
               "and a current driver. Choose 1 to check the CPU instead.")
    try:
        cap = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True, timeout=15
        ).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(message) from exc
    require(cap == "12.0", f"Detected compute capability {cap}. {message}")


def dependencies(kind):
    print("Checking the local tools. The first run needs an internet connection.")
    pip = [str(ROOT / "uv.exe"), "--no-config", "pip", "install",
           "--only-binary", ":all:", "--python", sys.executable]

    def install(*items):
        subprocess.run([*pip, *items], check=True)

    if kind == "compare":
        print("Installing the comparison libraries, including PyTorch for CUDA.")
        install("--default-index", "https://download.pytorch.org/whl/cu130",
                "torch==2.14.1+cu130")
        install("-r", "benchmarks/requirements.txt")
    else:
        deps = ["-r", "runtime/requirements.txt"] if kind == "cuda" else ["soundfile==0.14.0"]
        install(*deps, "psutil==7.2.2", "jiwer==4.0.0")


def cpu_check(target):
    import jiwer
    import psutil
    import soundfile as sf

    library = ROOT / "pico_scribe.dll"
    require(digest(library) == SDK_SHA, "Wrong SDK library. Extract a fresh kit.")
    sdk = c.CDLL(str(library))
    require(sdk.pico_scribe_abi_version() == 1, "This kit requires Pico Scribe ABI 1.")
    transcribe = sdk.pico_scribe_transcribe
    transcribe.argtypes = [c.c_char_p, c.c_void_p, c.c_size_t, c.c_char_p, c.c_size_t]
    output = c.create_string_buffer(8192)
    times, frames, actual, expected, examples = [], 0, [], [], []
    print("Running the CPU SDK on three short recordings.")
    for uid in CLIPS:
        with sf.SoundFile(DATA / f"{uid}.flac") as clip:
            samples = clip.frames
            pcm = clip.buffer_read(samples, dtype="float32")
        data = (c.c_float * samples).from_buffer(pcm)
        # A relative ASCII path also works in a non-ASCII Windows user folder.
        start = time.perf_counter()
        status = transcribe(b"runtime/portable/Nano.bin", data, samples, output, len(output))
        times.append(time.perf_counter() - start)
        require(status == 0, f"CPU recognition failed on {uid} (SDK error {status}).")
        frames += samples
        text = output.value.decode()
        actual.append(normalized(text))
        expected.append(normalized((DATA / f"{uid}.txt").read_text(encoding="utf8")))
        examples.append(f"{uid}.flac\n  Heard:     {text}\n  Reference: {expected[-1]}")
    scored = jiwer.process_words(expected, actual)
    report = {
        "protocol": "sdk-cpu-check-v1", "version": setup_model.VERSION, "clips": CLIPS, "sdk_sha256": SDK_SHA,
        "model_sha256": setup_model.MANIFEST["files"]["Nano.bin"]["sha256"],
        "audio_seconds": frames / 16000, **latency(times, frames / 16000),
        "words": sum(len(line.split()) for line in expected),
        "errors": scored.substitutions + scored.deletions + scored.insertions,
        "peak_ram_mb": round(psutil.Process().memory_info().peak_wset / 1e6, 2),
    }
    target.mkdir()
    write(target / "cpu-check.json", report)
    return (
        "CPU SDK check | 3 clips | No GPU\n"
        f"{report['audio_seconds']:.2f} seconds of audio in {report['timed_seconds']:.2f} seconds"
        f" ({report['rtfx']:.2f}x real time)\n"
        f"{report['errors']} word edits against {report['words']} reference words\n"
        f"Peak working set including Python: {report['peak_ram_mb']:.1f} MB\n"
        "Times include model reads and exclude FLAC decoding. This small check cannot "
        "reproduce the CUDA or Open ASR scores.\n\n" + "\n\n".join(examples)
    )


def native_run(target):
    machine = hardware()
    target.mkdir()
    rows = []
    for iteration in (1, 2):
        for panel in ("A", "B"):
            print(f"Pico Scribe pass {iteration} of 2, panel {panel} (128 recordings)")
            path = target / f"{NATIVE}-{iteration}-{panel}.json"
            subprocess.run([sys.executable, "-B", "-m", "benchmarks.worker", NATIVE,
                            panel, str(iteration), str(DATA), str(path)], check=True)
            rows.append(read(path))
    verify_audio(DATA)
    ranker = ROOT / "runtime/ranker.bin"
    for file in (MODEL, ranker):
        require(setup_model.matches(file, setup_model.MANIFEST["files"][file.name]),
                f"Changed model file: {file.name}")
    sizes = MODEL.stat().st_size, ranker.stat().st_size
    write(target / "performance.json", {
        **header(), "version": setup_model.VERSION, "hardware": machine,
        "scope": "Native CUDA only, two passes. No reference models or single-pass repeat.",
        "models": [aggregate(NATIVE, rows, sizes, 2)],
    })


def explain(report):
    lines = ["CUDA | 256 LibriSpeech files | 4,965 reference words", report["hardware"],
             "Higher speed is better. Lower word error rate (WER) is better.",
             "Times cover complete files. RAM is peak working set. VRAM is sampled."]
    rows = [(report["models"][0], "two passes, headline protocol")]
    if "same_session_recheck" in report:
        rows.append((report["same_session_recheck"], "one pass, compare with the four below"))
        rows.extend((row, "one pass") for row in report["models"][1:])
    for row, label in rows:
        lines.extend([
            "", f"{row['model']} ({label})",
            f"  {row['rtfx']:.2f}x real time | RTF {row['rtf']:.6f} | "
            f"WER {row['timing_panel_wer_pct']:.3f}% ({row['timing_panel_word_errors']} edits)",
            f"  Median {row['latency_p50_ms']:.1f} ms | 95th percentile {row['latency_p95_ms']:.1f} ms",
            f"  RAM {row['peak_ram_mb']:.1f} MB | VRAM {row['peak_vram_mb']:.1f} MB | "
            f"Model files {row['model_data_mb']:.1f} MB",
        ])
    return "\n".join(lines + ["", "This is the timing set. The seven-dataset Open ASR evaluation is separate."])


def main(kind):
    require(kind in ("cpu", "cuda", "compare"), "Choose a test in Run benchmark.cmd.")
    os.chdir(ROOT)
    preflight(kind)
    os.environ.update(HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    dependencies(kind)
    print("Checking all 257 recordings and reference texts.")
    verify_audio(DATA)
    print("Checking model files.")
    MODEL.parent.mkdir(exist_ok=True)
    setup_model.install(browser_only=kind == "cpu", build_studio=False)
    results = ROOT.parent / "Results"
    results.mkdir(exist_ok=True)
    target = results / (datetime.now().strftime("%Y-%m-%d %H-%M-%S-%f") + " " + kind)
    if kind == "cpu":
        summary = cpu_check(target)
    else:
        if kind == "compare":
            print("Checking the four comparison models. Missing checkpoints are downloaded.")
            subprocess.run([sys.executable, "-B", "-m", "benchmarks", "models"], check=True)
            measure(DATA, target)
        else:
            native_run(target)
        summary = explain(read(target / "performance.json"))
    summary = f"Pico Scribe {setup_model.VERSION}\n{summary}"
    (target / "Summary.txt").write_text(summary + "\n", encoding="utf8")
    print(f"\n{summary}\n\nSaved in Results\\{target.name}\\Summary.txt")


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except KeyboardInterrupt:
        sys.exit("Stopped. Existing results are unchanged.")
    except Exception as exc:
        sys.exit(f"\nBenchmark stopped. {exc}\nCheck available space and your connection. "
                 "For damaged files, extract a new copy of the ZIP.")
