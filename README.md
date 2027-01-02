# Pico Scribe

## Downloads

**[Desktop for Linux x86-64](https://github.com/mttcn83/pico-scribe/releases/tag/desktop-v1.2.0)** · Choose an audio track or a time range. Export SRT, WebVTT or JSON with the original timestamps. Use the CLI, the Python API or the microphone in Studio. Video and M4A input require FFmpeg. Includes the stable v1.0.1 model and a prebuilt CPU library. Compatible NVIDIA GPUs use CUDA automatically. [Installation and examples](pico_scribe/)

| Channel | Version | Use |
|:--|:--|:--|
| [Stable](https://github.com/mttcn83/pico-scribe/tree/stable) | [v1.0.1](https://github.com/mttcn83/pico-scribe/releases/tag/v1.0.1) | Default for the browser demo and installer. [Offline ZIP](https://github.com/mttcn83/pico-scribe/releases/download/v1.0.1/Pico-Scribe.zip) |
| [Latest](https://github.com/mttcn83/pico-scribe/tree/latest) | [v1.1.0-preview.1](https://github.com/mttcn83/pico-scribe/releases/tag/v1.1.0-preview.1) | Public encoder fine-tune and CPU runtime preview. [Offline ZIP](https://github.com/mttcn83/pico-scribe/releases/download/v1.1.0-preview.1/Pico-Scribe.zip) |
| [GGUF beta](https://github.com/mttcn83/pico-scribe/tree/v1.1.0-gguf.beta.1/gguf_asr) | [beta 1](https://github.com/mttcn83/pico-scribe/releases/tag/v1.1.0-gguf.beta.1) | Pico Scribe (312.5 MB) and Pico Scribe Large (2.14 GB). Requires the included Pico CPU runtime. [Installation and measurements](https://github.com/mttcn83/pico-scribe/blob/v1.1.0-gguf.beta.1/gguf_asr/README.md) |

Latest averaged 5.203% WER versus 5.221% for Stable. It made more word errors on AMI (+33), GigaSpeech (+46), VoxPopuli (+1). See the [seven-split comparison](https://github.com/mttcn83/pico-scribe/blob/v1.1.0-preview.1/OPEN_ASR.md) before switching. [Channel manifest and checksums](channels.json)

## Stable v1.0.1

On-device English speech recognition with a **312 MB model**. The native CUDA engine transcribed 59 minutes and 53 seconds of audio in 20.2 seconds across two passes on an RTX 5060 Laptop GPU. It ran at **177.76× real time** with **327 MB peak RAM** and **270 MB sampled peak VRAM**.

[Try in browser](https://mttcn83.github.io/pico-scribe/try/) · [Download offline ZIP (287 MB)](https://github.com/mttcn83/pico-scribe/releases/latest/download/Pico-Scribe.zip) · [CUDA setup](#run-the-cuda-engine) · [CLI and Python](USAGE.md) · [Model card](MODEL_CARD.md)

**[App SDK (experimental)](sdk/)** · [Download prebuilt libraries](https://github.com/mttcn83/pico-scribe/releases/download/v1.0.1/Pico-Scribe-SDK-Experimental-c3aba01.zip) for Windows x64 and Android ARM64. Download the [stable model](https://github.com/mttcn83/pico-scribe/releases/download/v1.0.1/Nano.bin) ([SHA-256](https://github.com/mttcn83/pico-scribe/releases/download/v1.0.1/SHA256SUMS)) or run `python setup_model.py --sdk-only` from this checkout. The SDK runs on CPU and supports partial offload on compatible Android devices.

**[Run a benchmark on Windows](https://github.com/mttcn83/pico-scribe/releases/download/v1.0.1/Pico-Scribe-Benchmarks-Windows-x64.zip)** · Extract the ZIP, double-click **Run benchmark.cmd** and choose a test. The kit sets up its own Python environment and saves a plain-language summary. [Which test should I use?](quickcheck/)

**Studio v1.0.1** adds [live speed and memory readings](USAGE.md#reading-the-live-meters). The benchmarks below were measured on v1.0.0.

## GPU comparison

Each engine transcribed the same 256 LibriSpeech recordings once on the same laptop. Pico Scribe ran at **173.01×** in this comparison, 6.8 times the throughput of stock Nano and 15 times the throughput of full Cohere. All of its transcripts matched the separate two-pass run. An [additional run](BENCHMARKS.md#replication-with-the-published-cli) of the two-pass test measured **171.07×**.

| Engine | Speed | Peak RAM | Sampled VRAM | Model files | WER |
|:--|--:|--:|--:|--:|--:|
| **Pico Scribe** | **173.01×** | **327 MB** | **270 MB** | **331 MB** | **2.739%** |
| Cohere Transcribe 2.0 Nano | 25.47× | 2,025 MB | 1,417 MB | 912 MB | 2.820% |
| Cohere Transcribe 2.0 | 11.53× | 5,208 MB | 5,043 MB | 4,295 MB | 2.417% |
| Parakeet TDT 0.6B v2 | 43.90× | 3,118 MB | 1,646 MB | 2,472 MB | 2.598% |
| Whisper large-v3 Turbo | 25.91× | 3,365 MB | 2,013 MB | 1,618 MB | 4.330% |

Pico Scribe uses custom CUDA kernels. The other models ran in Transformers with BF16 inference. Model files include the native 18.6 MB ranking index for Pico Scribe. RAM is the peak process working set. GPU samples can miss short spikes. WER is word error rate on these 256 files. All sizes use decimal MB.

[Latency and scoring](BENCHMARKS.md) · [Repeat the comparison](quickcheck/) · [Command-line instructions](benchmarks/README.md) · [Raw figures](benchmarks/performance.json)

## Accuracy

Across seven public English Open ASR splits, Pico Scribe averaged **5.22% word error rate**, stock Nano **5.27%** and full Cohere **4.54%**. Lower is better. The difference from Nano is within sampling uncertainty. Full Cohere scored better on every split. [See results by dataset](OPEN_ASR.md).

## Browser and offline use

The browser runs a CPU engine on the same weights. It averaged **2.54× real time** in desktop Brave on a separate set of recordings. The browser uses a lighter decoder and can return different text.

Open the [studio](https://mttcn83.github.io/pico-scribe/try/) and choose **Load model**. Your browser downloads 312 MB, checks each part and can keep the model locally. Audio and transcripts stay on your device.

Choose **Open audio** or **Start recording**. For reading practice, pick one of 42 passages or paste your own. The recognizer receives only the audio. Imports are limited to 10 minutes and 32 MB. WebAssembly SIMD and Web Audio are required. We haven't benchmarked a physical phone.

To work offline, extract [Pico-Scribe.zip](https://github.com/mttcn83/pico-scribe/releases/latest/download/Pico-Scribe.zip), open **Pico Scribe.html** and select the included **Nano.bin**. If local pages cannot access your microphone, import a recording or use the HTTPS studio.

## Run the CUDA engine

The Windows instructions below require Windows x64, an NVIDIA driver and compute capability 12.0. We tested Python 3.12 and an RTX 5060 Laptop GPU. Start in PowerShell with Git and Python installed.

```powershell
git clone https://github.com/mttcn83/pico-scribe.git
Set-Location pico-scribe
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r runtime/requirements.txt
.\.venv\Scripts\python setup_model.py
.\.venv\Scripts\python runtime/studio_server.py
```

The installer verifies the files against [release.json](release.json). After setup, double-click **Pico Scribe.cmd** to reopen the studio. The local server binds to loopback. If the GPU engine cannot start, the browser handles transcription.

For a file, run `.\.venv\Scripts\python runtime/nano.py recording.wav`. The script saves the transcript next to the recording.

## Model and research

The English runtime uses a quantized adaptation of [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano). The encoder uses four- and five-bit projections calibrated on training speech. Large decoder matrices use eight bits. The pack omits unused adapter tensors. The native engine ranks several transcript candidates and the browser uses a lighter decoder. Their results can differ.

[Evaluate your recordings](evaluation/README.md) · [Train and score separate LoRA checkpoints](training/README.md). The compact deployed engines do not load those research checkpoints.

## Releases

[Stable download](https://github.com/mttcn83/pico-scribe/releases/latest) follows the most recent stable tag. The [latest branch](https://github.com/mttcn83/pico-scribe/tree/latest) tracks public previews. For repeatable results, use the [v1.0.1 release](https://github.com/mttcn83/pico-scribe/releases/tag/v1.0.1) with its matching source and [SHA-256 checksums](SHA256SUMS). Each new release gets its own tag.

[Changelog and rollback](CHANGELOG.md) · [Release checks](RELEASING.md) · [Privacy and security](SECURITY.md) · [Roadmap](ROADMAP.md)

## License

Original Pico Scribe contributions by [mttcn83](https://github.com/mttcn83) are licensed under [CC BY-NC 4.0](LICENSE). For noncommercial sharing, credit the project, link the license and mark changes.

Cohere’s original model and tokenizer remain under [Apache 2.0](licenses/Apache-2.0.txt). Existing rights in those files and third-party material are unchanged. See [notices and modifications](runtime/NOTICES.txt), [training sources](training/PROVENANCE.md) and [font licenses](runtime/studio/ASSETS.md). Pico Scribe is independent of Cohere.
