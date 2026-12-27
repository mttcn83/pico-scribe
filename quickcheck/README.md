# Repeating the benchmarks

This kit runs **Pico Scribe v1.1.0-preview.1**. Keep its files separate from the [stable v1.0.1 benchmark kit](https://github.com/mttcn83/pico-scribe/releases/download/v1.0.1/Pico-Scribe-Benchmarks-Windows-x64.zip).

[Download the Windows x64 kit (47 MB)](https://github.com/mttcn83/pico-scribe/releases/download/v1.1.0-preview.1/Pico-Scribe-Benchmarks-Windows-x64.zip) · [SHA-256](https://github.com/mttcn83/pico-scribe/releases/download/v1.1.0-preview.1/Pico-Scribe-Benchmarks-Windows-x64.zip.sha256)

1. Right-click the downloaded ZIP, choose **Extract All** and open the extracted folder. Use a short path such as `C:\Pico` if Windows reports a long filename.
2. Close games and other GPU work. Double-click **Run benchmark.cmd**. Choose a test with the number keys.
3. Open **Results** and then the newest folder. **Summary.txt** contains your scores. You can rerun the test without overwriting earlier results.

| Key | What you want to check | Requirements |
|---|---|---|
| **1** | Does the native SDK work on this PC? Compare three transcripts with the reference text in `Summary.txt`. You can play the clips from `files/recordings`. | CPU only, allow 2 GB free |
| **2** | How fast does Pico Scribe run on my GPU? Time two passes over the same 256 files. | Compatible NVIDIA GPU, allow 2 GB free |
| **3** | How does it compare against stock Nano, full Cohere, Parakeet v2 and Whisper Turbo? Use the single-pass rows to compare engines. | Compatible NVIDIA GPU, allow 25 GB free |

The GPU tests require an NVIDIA driver and a primary GPU with **compute capability 12.0**. The launcher checks this before fetching models. A different GPU can still run **1**. To try your own audio on another device, use [Studio](https://mttcn83.github.io/pico-scribe/try/) and choose **Open audio**.

## First run

The kit includes the public audio, reference text, Windows x64 SDK and [uv](https://github.com/astral-sh/uv/releases/tag/0.14.0). It downloads Python 3.12.16, prebuilt packages and the verified Pico Scribe weights into the extracted folder. No Git, compiler or system Python installation is needed. Keep the folder in place to reuse the environment.

Test **3** also downloads CUDA PyTorch and missing reference models. Those models occupy about 9.3 GB in the standard Hugging Face cache. Removing the kit leaves this shared cache intact. Downloads and setup time are excluded from the scores. The tests use no microphone and upload no results.

## Reading your numbers

- **Speed** of 2× means a minute of audio took 30 seconds. **RTF** is the inverse, so 2× corresponds to 0.5.
- **Word error rate** counts incorrect, missing and extra words relative to the reference. Fewer errors are better. The timing set has 4,965 reference words. The [seven-dataset evaluation](../OPEN_ASR.md) measures accuracy on different recordings.
- **Latency** is time to finish a file. A 95th percentile of 80 ms means about 95% of files finished in 80 ms or less.
- **RAM** is peak process memory. **VRAM** is sampled, so brief spikes may be missed.

The [published figures](../BENCHMARKS.md) came from an RTX 5060 Laptop GPU. Power settings, temperature and other work can change speed. For comparisons on one machine, keep the power source and other workloads the same. Keep the JSON files in your results folder for detailed checks. Only test **3** produces a full five-engine report for the [regression checker](../benchmarks/README.md#regression-checks).

## Audit or rebuild the kit

The [launcher](Run%20benchmark.cmd) calls [run.py](run.py). GPU tests reuse the original worker, scoring functions, hardware counters, warmup and file order. The packager includes only the 257 LibriSpeech files and labels matching the [public manifest](../benchmarks/utterances.csv). See [credits and licenses](Read%20me.txt).

With the [benchmark dependencies and prepared data](../benchmarks/README.md#reproduce-the-measurement), run this from the repository root. The packager verifies the SDK, uv and all recordings before writing a new archive.

```powershell
python -m quickcheck.package ..\scribe-data dist\Pico-Scribe-Benchmarks-Windows-x64.zip
```
