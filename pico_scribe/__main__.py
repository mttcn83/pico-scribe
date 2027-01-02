"""Launch the local Studio without arguments, or transcribe files in order."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    if sys.argv[1:] not in (["--help"], ["-h"]) and not (Path(__file__).parent / "_generated/nano.py").is_file():
        raise RuntimeError("Run python setup_model.py before the first launch.")
    if not sys.argv[1:] or sys.argv[1] in ("--no-open", "--port", "--lifetime"):
        from ._generated import studio_server
        return studio_server.main()

    cli = argparse.ArgumentParser(description=__doc__)
    output = cli.add_mutually_exclusive_group()
    output.add_argument("--export", choices=("srt", "vtt", "json"),
                        help="write timed segments beside each input and print the output path")
    output.add_argument("--save", action="store_true", help="also save a new transcript beside each file")
    cli.add_argument("files", type=Path, nargs="+")
    args = cli.parse_args()
    from . import Transcriber
    from ._generated.nano import save, sf

    failed = False
    with Transcriber() as asr:
        print(f"Pico Scribe · {asr.backend.upper()}", file=sys.stderr)
        for path in args.files:
            try:
                if args.export:
                    from .captions import save as save_captions
                    print(save_captions(path, asr.segments(path), args.export), flush=True)
                    continue
                text = asr(path)
                print(text, flush=True)
                if args.save:
                    print("Saved", save(path, text), file=sys.stderr)
            except (OSError, ValueError, sf.LibsndfileError) as exc:
                print(path, exc, file=sys.stderr)
                failed = True
    return int(failed)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
