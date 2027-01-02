# Pico Scribe Desktop 1.1.0

Transcribe English recordings locally from a terminal, a Python program, or the microphone in Studio. Desktop uses the stable v1.0.1 model. It selects a compatible NVIDIA GPU at startup and uses the CPU on other machines.

## Linux x86-64

[Download the Linux archive](https://github.com/mttcn83/pico-scribe/releases/download/desktop-v1.1.0/Pico-Scribe-Desktop-1.1.0-linux-x86_64.tar.gz) and its [SHA-256 checksum](https://github.com/mttcn83/pico-scribe/releases/download/desktop-v1.1.0/Pico-Scribe-Desktop-1.1.0-linux-x86_64.tar.gz.sha256) into the same directory. The archive includes the stable model, ranking index, CPU library, CUDA kernel and offline Studio.

Use a glibc-based distribution, Python 3.12 with venv or uv, and a writable directory. The first launch installs Python dependencies into a local `.venv`. With uv it can also download Python 3.12. Later runs work offline. No compiler or PyTorch is required.

```sh
sha256sum -c Pico-Scribe-Desktop-1.1.0-linux-x86_64.tar.gz.sha256
tar -xzf Pico-Scribe-Desktop-1.1.0-linux-x86_64.tar.gz
cd Pico-Scribe-Desktop-1.1.0-linux-x86_64
./pico-scribe
```

This opens Studio on 127.0.0.1. Use `./pico-scribe --no-open` to print the address instead. Press Ctrl+C in the terminal to stop Studio. For the fully offline browser version, open `runtime/portable/Pico Scribe.html` and select `Nano.bin` from the same folder.

## Transcribe files

```sh
./pico-scribe "voice memo.wav" interview.flac
./pico-scribe --save interview.flac
```

Transcripts go to standard output. Diagnostics and the selected backend go to standard error. With `--save` each transcript is also written beside its recording as a new UTF-8 file, for example `interview.nano.txt`. Existing files are preserved. For a batch, one engine handles the files in order. A failed input returns a nonzero exit status.

## Captions and media

Export subtitles for a video editor, a WebVTT track for a browser, or a JSON timeline for an app.

```sh
./pico-scribe --export srt lecture.mp4
./pico-scribe --export vtt interview.wav
./pico-scribe --export json "phone memo.m4a" talk.webm
```

Each command prints the new file path. For example, a second export to `lecture.nano.srt` creates `lecture.nano-2.srt`. JSON contains an array of objects with integer `start_ms`, `end_ms` and a `text` string. Silence produces no cues. Use `--save` separately for plain text.

WAV and FLAC work with the included audio reader. For local MP4, MOV, M4V, M4A, AAC, 3GP, MKV, MKA and WebM files, install FFmpeg on your PATH. The CLI and Python API decode the first audio track locally in bounded blocks. FFmpeg is optional and distributed separately.

Timing follows speech regions in the audio. Long stretches are split near quiet points into windows of at most eight seconds. These approximate phrase boundaries can shift with noise and overlapping voices. Captions use shorter recognition windows than plain text, so wording can differ. Check timing and line breaks before publishing.

## Python

From the extracted directory, use `.venv/bin/python` after the first launch. Run the following from that directory.

```python
from pico_scribe import Transcriber

with Transcriber() as asr:
    print(asr.backend)
    print(asr("interview.flac"))
    for cue in asr.segments("interview.flac"):
        print(cue.start_ms, cue.end_ms, cue.text)
```

Keep the transcriber on the thread that created it. For raw input call `asr.transcribe_pcm(samples)` with up to 35 seconds of finite mono float audio at 16 kHz. File input handles longer recordings, downmixing and resampling.

## Hardware and limits

Desktop targets x86-64 Linux. Caption export was tested on CPU. CUDA requires compute capability **12.0** and a driver supporting the bundled kernel and conditional CUDA graphs. CPU transcription uses the portable SDK, divides audio at quiet points to fit 16-second windows and omits the CUDA ranking pass. Transcripts can differ, especially near cuts. Throughput depends on hardware. The published Windows CUDA figures describe a separate benchmark.

Audio stays on the device. The local Studio serves its interface on loopback and can fall back to WebAssembly if native startup fails. Choose a trusted machine and keep the installation files and transcripts private.

## From source

Use the [Desktop tag](https://github.com/mttcn83/pico-scribe/tree/desktop-v1.1.0) for a reproducible checkout. From the project root on Linux, with Python 3.12 and GCC or Clang installed, run

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r runtime/requirements.txt
python setup_model.py
python -m pico_scribe
python -m pico_scribe interview.flac
```

Windows source users can run the same Python commands in PowerShell with `.\.venv\Scripts\python.exe` after `py -3.12 -m venv .venv`. For CPU compilation use LLVM-MinGW or install Zig with `python -m pip install ziglang`. The downloadable archive targets Linux only.

Setup verifies the model and ranking index and generates host bindings under `pico_scribe/_generated/`. To reuse local assets, pass `--from-dir` with the directory containing the stable `Pico-Scribe.zip` and `ranker.bin`. Rerun setup after changing source versions. Run `python -m pico_scribe.build` to prebuild for CPU, followed by `python -m unittest -v pico_scribe.test_desktop`. Set `PICO_SCRIBE_CLIPS` to the directory containing the [three integration recordings](https://github.com/mttcn83/pico-scribe/blob/desktop-v1.1.0/sdk/README.md#verify-an-integration) for speech checks.

To roll back, stop the launcher and use [Desktop 1.0.0](https://github.com/mttcn83/pico-scribe/releases/tag/desktop-v1.0.0) in its own folder. Stable, preview and GGUF assets have independent versions.

## License

Original Pico Scribe contributions by mttcn83 are licensed under CC BY-NC 4.0. The original Cohere Transcribe 2.0 Nano model and tokenizer retain their Apache 2.0 terms. See the included LICENSE, licenses/Apache-2.0.txt and runtime/NOTICES.txt.
