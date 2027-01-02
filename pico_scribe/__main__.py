"""Launch the local Studio without arguments, or transcribe files in order."""
import argparse
import json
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
    output.add_argument("--list-tracks", action="store_true",
                        help="print audio track metadata as JSON per file without loading the model")
    cli.add_argument("--audio-track", type=int, help="audio track number, starting at 1 (default)")
    cli.add_argument("--start", type=float, help="start in seconds, keeping source caption times")
    cli.add_argument("--end", type=float, help="stop in seconds from the beginning of the file")
    cli.add_argument("files", type=Path, nargs="+")
    args = cli.parse_args()
    from . import Transcriber
    from ._generated.nano import save, sf

    from .media import Selection, audio_tracks

    options = {key: value for key, value in vars(args).items()
               if key in ("start", "end", "audio_track") and value is not None}
    failed = False
    if args.list_tracks:
        if options:
            cli.error("--list-tracks cannot be combined with track or time selection")
        for path in args.files:
            try:
                print(json.dumps(dict(file=str(path), tracks=audio_tracks(path))), flush=True)
            except (OSError, ValueError, sf.LibsndfileError) as exc:
                print(path, exc, file=sys.stderr)
                failed = True
        return int(failed)
    try:
        Selection.from_seconds(**options)
    except ValueError as exc:
        cli.error(str(exc))
    with Transcriber() as asr:
        print(f"Pico Scribe · {asr.backend.upper()}", file=sys.stderr)
        for path in args.files:
            try:
                if args.export:
                    from .captions import save as save_captions
                    print(save_captions(path, asr.segments(path, **options), args.export), flush=True)
                    continue
                text = asr(path, **options)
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
