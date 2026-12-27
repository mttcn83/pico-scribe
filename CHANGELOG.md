# Release history

## [v1.1.0-preview.1](https://github.com/mttcn83/pico-scribe/releases/tag/v1.1.0-preview.1) · Latest preview

The encoder fine-tune changes 267,871 stored values. The model remains 312,306,176 bytes. The CUDA engine uses a smaller ranking index and a vocabulary decoder. The CPU worker releases consumed audio buffers earlier. The SDK ships a versioned C interface, six desktop libraries, four Android builds and Swift package source.

The preview has [split-level regressions](OPEN_ASR.md) and remains opt-in. [Stable v1.0.1](https://github.com/mttcn83/pico-scribe/releases/tag/v1.0.1) still serves the hosted Studio and default downloads. Keep separate checkouts for each version.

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
