"""Run with python -m benchmarks from the repository root."""

import argparse
import os
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

from .compare import compare
from .metrics import aggregate, header
from .protocol import (
    NAMES,
    NATIVE,
    REFERENCES,
    ROOT,
    checkpoints,
    prepare,
    read,
    require,
    verify_audio,
    write,
)


def hardware():
    import winreg

    require(
        os.environ.get("CUDA_VISIBLE_DEVICES", "0") == "0", "Use the primary NVIDIA GPU"
    )
    info = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=name", "--format=csv,noheader"],
        text=True,
    ).strip()
    with winreg.OpenKey(
        winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
    ) as key:
        cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0]
    cpu = " ".join(cpu.replace("(R)", "").replace("(TM)", "").split())
    return f"{info}, {cpu}, Windows {platform.release()}"


def measure(data, output):
    require(
        sys.platform == "win32",
        "Dedicated GPU and working set counters require Windows",
    )
    require(not output.exists(), "Use a new output directory")
    machine = hardware()
    verify_audio(data)
    sizes = checkpoints(offline=True)
    output.mkdir(parents=True)

    def worker(name, panel, iteration):
        path = output / f"{name}-{iteration}-{panel}.json"
        print(f"{name} pass {iteration} panel {panel}", flush=True)
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "benchmarks.worker",
                name,
                panel,
                str(iteration),
                str(data),
                str(path),
            ],
            cwd=ROOT,
            check=True,
        )
        return read(path)

    groups = {key: [] for key in NAMES}
    for i in (1, 2):
        for panel in ("A", "B"):
            groups[NATIVE].append(worker(NATIVE, panel, i))
    for panel in ("A", "B"):
        for name in REFERENCES:
            groups[name].append(worker(name, panel, 1))
    repeat = [worker(NATIVE, panel, 3) for panel in ("A", "B")]
    verify_audio(data)
    require(sizes == checkpoints(offline=True), "Checkpoint sizes changed")
    report = {
        **header(),
        "version": read(ROOT / "release.json")["version"],
        "hardware": machine,
        "benchmark": "English LibriSpeech test recordings, half clean and half other",
        "runtime": f"Pico Scribe native CUDA. Other models used Transformers {version('transformers')} and PyTorch {version('torch')} with BF16 inference. Parakeet used the v2 HF conversion.",
        "timing": "Warm whole-file decoding at batch one. Each 128-file panel used a fresh process.",
        "memory": "Decimal MB. Process peak working set and sampled dedicated GPU usage.",
        "storage": "Serialized weights and the native ranking index, excluding code and dependencies.",
        "scope": "Two primary native passes, one per reference, then one native check. WER counts words once.",
        "models": [
            aggregate(name, groups[name], sizes[name], 2 if name == NATIVE else 1)
            for name in NAMES
        ],
    }
    # Compare all three native passes for output drift before isolating the
    # final pass for the separate single-pass comparison.
    aggregate(NATIVE, groups[NATIVE] + repeat, sizes[NATIVE], 3)
    report["same_session_recheck"] = aggregate(
        NATIVE, [{**row, "pass": 1} for row in repeat], sizes[NATIVE], 1
    )
    write(output / "performance.json", report)
    print(output / "performance.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser(
        "prepare", help="Extract and validate the 257 FLAC files"
    )
    prep.add_argument("data", type=Path)
    prep.add_argument(
        "--shards", type=Path, help="Root of an existing LibriSpeech Parquet snapshot"
    )
    prep.add_argument("--offline", action="store_true")
    models = commands.add_parser("models", help="Cache and verify all checkpoints")
    models.add_argument("--offline", action="store_true")
    verify = commands.add_parser(
        "verify", help="Verify recordings and labels without loading a model"
    )
    verify.add_argument("data", type=Path)
    run = commands.add_parser("run", help="Run the full Windows CUDA comparison")
    run.add_argument("data", type=Path)
    run.add_argument("output", type=Path)
    diff = commands.add_parser(
        "compare", help="Fail on a regression or incompatible measurements"
    )
    diff.add_argument("baseline", type=Path)
    diff.add_argument("candidate", type=Path)
    diff.add_argument(
        "--accuracy",
        type=Path,
        nargs=2,
        metavar=("BASELINE", "CANDIDATE"),
        help="Also check separate seven-split Open ASR aggregates",
    )
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.data, args.shards, args.offline)
    elif args.command == "models":
        print(checkpoints(args.offline))
    elif args.command == "verify":
        verify_audio(args.data)
        print("Verified all recordings and references.")
    elif args.command == "run":
        measure(args.data.resolve(), args.output.resolve())
    else:
        losses = compare(
            read(args.baseline),
            read(args.candidate),
            *(read(path) for path in (args.accuracy or ())),
        )
        if losses:
            print("\n".join(losses), file=sys.stderr)
            return 1
        print("No measured regression.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.CalledProcessError,
    ) as exc:
        sys.exit(f"Benchmark failed: {exc}")
