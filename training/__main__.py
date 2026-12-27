"""Train external LoRA weights on the frozen Pico Scribe transcription model."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import zipfile

from safetensors import SafetensorError

from .layout import Runtime, require


def parser():
    p = argparse.ArgumentParser(prog="python -m training", description=__doc__)
    subs = p.add_subparsers(dest="command", required=True)
    check = subs.add_parser("check-data", help="Audit local JSONL and audio on CPU")
    verify = subs.add_parser("verify", help="Verify all model hashes and adapter values on CPU")
    train = subs.add_parser("train", help="Train a fresh adapter or continue a checkpoint on CUDA")
    export = subs.add_parser("export", help="Legacy only: replace an embedded adapter in a new runtime")
    for cmd in (verify, train, export):
        cmd.add_argument("--runtime", type=Path, default=Path("runtime"))
        cmd.add_argument("--seed", type=Path,
                         help="Optional local checkpoint directory or zip. Required for legacy runtimes.")
    for cmd in (check, verify, train):
        cmd.add_argument("--data", type=Path, required=cmd != verify, help="Training manifest")
        cmd.add_argument("--held-out", type=Path, help="Optional speaker and audio overlap check")
    for cmd in (verify, train):
        cmd.add_argument("--random-seed", type=int, default=5251)
        cmd.add_argument("--augmentation", type=float, default=0.50)
        cmd.add_argument("--teacher", type=float, default=0.30)
    verify.add_argument("--smoke", action="store_true",
                        help="CPU forward/backward on a generated tone or the first --data clip")
    train.add_argument("--anchor-body", action="store_true",
                       help="Focus label supervision on verified cut starts. Requires --held-out.")
    train.add_argument("--steps", type=int, default=960)
    train.add_argument("--save-every", type=int, default=320)
    train.add_argument("--lr", type=float, default=3e-5)
    train.add_argument("--max-batch", type=int, default=10)
    train.add_argument("--batch-seconds", type=float, default=140)
    train.add_argument("--aux-fraction", type=float, default=0.52,
                       help="Target auxiliary + dialogue share when these pools are present")
    train.add_argument("--dialog-fraction", type=float, default=0.20,
                       help="Target share of all examples assigned to the optional dialogue pool")
    for cmd in (export, train):
        cmd.add_argument("--output", type=Path, required=True, help="New output directory")
    export.add_argument("--adapter", type=Path, required=True, help="New PEFT directory or zip")
    export.add_argument("--portable", action="store_true",
                        help="Regenerate and verify both HTML workers from the trusted runtime")
    return p


def run(args):
    if args.command in ("verify", "train"):
        require(0 <= args.teacher <= 1 and 0 <= args.augmentation <= 1,
                "Teacher and augmentation weights must be in [0,1]")
        require(0 <= args.random_seed <= 2**63-1, "Invalid random seed")
        require(args.data or not args.held_out, "Supply --data with --held-out")
    if args.command == "train":
        if args.anchor_body:
            require(0 < args.teacher < 1, "--anchor-body needs 0 < --teacher < 1")
            require(args.held_out is not None, "--anchor-body needs a disjoint --held-out manifest")
        require(args.steps > 0 and args.save_every > 0 and args.max_batch > 0,
                "Steps, save-every and max-batch must be positive")
        require(0 < args.lr and math.isfinite(args.lr), "Expected finite positive learning rate")
        require(1 <= args.batch_seconds and math.isfinite(args.batch_seconds),
                "Expected at least one batch second")
        require(0 < args.aux_fraction < 1 and 0 < args.dialog_fraction < 1,
                "Sampling fractions must be strictly between zero and one")
    if args.command != "check-data":
        runtime = Runtime(args.runtime, args.seed, getattr(args, "random_seed", 5251))
    if args.command in ("train", "export"):
        dest = args.output.resolve()
        require(not dest.is_relative_to(runtime.root), "Choose an output outside the runtime")
        if args.seed is not None:
            require(not dest.is_relative_to(args.seed.resolve()), "Choose an output outside the seed")
    if args.command == "export":
        from .export import export_runtime
        return export_runtime(runtime, args.adapter, args.output, args.portable)
    report = {}
    if args.data:
        from .data import audit
        rows, report["data"] = audit(args.data, args.held_out,
                                     anchor_body=getattr(args, "anchor_body", False))
    if args.command == "check-data":
        return report
    if args.command == "verify" and not args.smoke:
        report["runtime"] = runtime.verify()
        return report
    if args.command == "verify":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.update(HF_HUB_OFFLINE="1", USE_HUB_KERNELS="NO", TOKENIZERS_PARALLELISM="false")
    import torch
    from .fit import smoke, train
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    if args.command == "verify":
        report["smoke"] = smoke(runtime, rows[0] if args.data else None, args)
    else:
        train(runtime, rows, report["data"], args)
    report["runtime"] = runtime.report()
    return report


def main():
    try:
        result = run(parser().parse_args())
    except ImportError as exc:
        print(f"Dependency missing or incompatible: {exc}. Check training/README.md.", file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError, KeyError, zipfile.BadZipFile, SafetensorError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
