# Release history

[Latest preview v1.1.0-preview.1](https://github.com/mttcn83/pico-scribe/releases/tag/v1.1.0-preview.1) is available separately. [Compare it with stable](https://github.com/mttcn83/pico-scribe/blob/v1.1.0-preview.1/OPEN_ASR.md).

The [stable download](https://github.com/mttcn83/pico-scribe/releases/latest/download/Pico-Scribe.zip) follows the current stable checkpoint. Each numbered release preserves the matching source, CUDA engine, ranking index, offline build, manifest and checksums. Use a versioned link to pin an experiment.

## [Desktop 1.2.0](https://github.com/mttcn83/pico-scribe/releases/tag/desktop-v1.2.0) · 2027-01-02

- Transcribe a time range with `--start` and `--end`. Subtitle and JSON timestamps stay on the source timeline.
- Inspect audio streams with `--list-tracks` and choose one with `--audio-track`. The first track remains the default.

[CLI and Python examples](pico_scribe/README.md#time-ranges-and-audio-tracks). Desktop still uses stable v1.0.1.

## [Desktop 1.1.0](https://github.com/mttcn83/pico-scribe/releases/tag/desktop-v1.1.0) · 2027-01-01

- Save timed phrases as SRT, WebVTT or JSON. Python callers can iterate over `Transcriber.segments(path)`.
- Read the first audio track of a local video or phone memo with an optional FFmpeg installation. [Commands and timing limits](pico_scribe/README.md#captions-and-media)

Desktop uses the same stable v1.0.1 weights. The browser, native inference engines and model channels are unchanged.

## Stable model download · 2027-01-01

SDK users can [download Nano.bin directly](https://github.com/mttcn83/pico-scribe/releases/download/v1.0.1/Nano.bin) or run `python setup_model.py --sdk-only` from the current main branch. The installer checks the file before use and skips the Studio build. [Offline setup and checksum](sdk/README.md#verify-the-stable-model)

The file contains the original v1.0.1 weights. The checkpoint, runtime and benchmark results are unchanged.

## [Desktop 1.0.0](https://github.com/mttcn83/pico-scribe/releases/tag/desktop-v1.0.0) · 2026-12-31

The Linux x86-64 archive includes the stable weights, CPU library, ranking index and CUDA kernel. The launcher selects the backend at startup. Run it without a filename to open the local Studio, or pass recordings to write transcripts to standard output. [CLI and Python examples](pico_scribe/)

Desktop is versioned separately. The stable v1.0.1 checkpoint, public preview, GGUF beta and browser downloads are unchanged.

## [v1.0.1](https://github.com/mttcn83/pico-scribe/releases/tag/v1.0.1) · 2026-12-27

Studio now shows [speed and memory during transcription](USAGE.md#reading-the-live-meters). Speed counts unique audio once and includes time spent on repeated previews. Browser sessions show WebAssembly linear memory. Native Windows sessions show the server process working set.

The homepage separates native benchmark figures from the browser demo. Studio uses more of the screen on wide displays and shows the number of verified megabytes during the initial download.

The v1.0.0 weights, ranking index, inference engines and published measurements are unchanged. The offline ZIP and its checksum changed with Studio.

[Offline ZIP](https://github.com/mttcn83/pico-scribe/releases/download/v1.0.1/Pico-Scribe.zip) · [Source](https://github.com/mttcn83/pico-scribe/tree/v1.0.1) · [Checksums](https://github.com/mttcn83/pico-scribe/releases/download/v1.0.1/SHA256SUMS)

## [v1.0.0](https://github.com/mttcn83/pico-scribe/releases/tag/v1.0.0) · 2026-12-27

First public Pico Scribe checkpoint.

- One 312,306,176-byte English model with mixed four-, five- and eight-bit quantization.
- Windows CUDA engine with custom kernels, voice activity detection and transcript ranking. The native index adds 18,635,962 bytes.
- Browser and offline Studio with local WebAssembly inference, live transcription and audio import.
- [Matched GPU comparison](BENCHMARKS.md), [Open ASR measurements](OPEN_ASR.md) and [reproduction tools](benchmarks/README.md).

[Offline ZIP](https://github.com/mttcn83/pico-scribe/releases/download/v1.0.0/Pico-Scribe.zip) · [Source](https://github.com/mttcn83/pico-scribe/tree/v1.0.0) · [Checksums](https://github.com/mttcn83/pico-scribe/releases/download/v1.0.0/SHA256SUMS)

## Rollback

For offline use, extract a [numbered release](https://github.com/mttcn83/pico-scribe/releases) into a separate folder. Open its HTML file with the model in that same folder.

For CUDA, keep the current installation intact and check out the desired tag alongside it. For example, run these commands from the current source checkout.

```powershell
git fetch origin --tags
git worktree add --detach ../scribe-v1.0.0 v1.0.0
Set-Location ../scribe-v1.0.0
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r runtime/requirements.txt
.\.venv\Scripts\python setup_model.py
```

The installer fetches the exact model and ranker specified by that tag. Keep the source, binaries and model from one version together. v1.0.0 is the first available rollback point.
