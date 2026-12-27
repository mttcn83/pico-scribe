# Pico Scribe v1.1.0-preview.1

English speech recognition on your device. This is the **Latest** preview. The [Stable release v1.0.1](https://github.com/mttcn83/pico-scribe/releases/tag/v1.0.1) remains the default for [hosted Studio](https://mttcn83.github.io/pico-scribe/try/) and regular downloads.

[Offline Studio](https://github.com/mttcn83/pico-scribe/releases/download/v1.1.0-preview.1/Pico-Scribe.zip) · [CPU SDK](sdk/) · [Windows benchmark kit](quickcheck/) · [CLI and Python](USAGE.md) · [Model card](MODEL_CARD.md)

## What changed

The encoder fine-tune fits in the same **312 MB** model. The native ranking index shrank by 2.07 MB. On two laptop efficiency cores, the offline browser worker processed the same 24 recordings at **2.09× real time**, up from 1.60×. Peak renderer memory increased from 253.62 to 254.82 MB.

| Native CUDA, 256 files × 4 passes | Stable v1.0.1 | Latest v1.1.0-preview.1 |
|:--|--:|--:|
| Throughput | 177.46× | 176.77× |
| Peak process RAM | 325.88 MB | 308.65 MB |
| Sampled GPU memory | 270.25 MB | 270.23 MB |
| Weights and ranking index | 330.94 MB | 328.87 MB |

Windows 11, RTX 5060 Laptop GPU. These are warm file timings. The browser runs a separate CPU decoder. [Latency, hardware and the five-engine comparison](BENCHMARKS.md)

## Accuracy

Mean word error rate was **5.203%** for Latest and **5.221%** for Stable. Across 1,548,677 reference words, Latest made 135 fewer word errors. The paired 95% interval for the change from Stable includes zero. Full Cohere 2.0 averaged **4.538%**. The preview made more errors on AMI (+33), GigaSpeech (+46), VoxPopuli (+1). [See all seven splits](OPEN_ASR.md).

## Try the preview

Extract [Pico-Scribe.zip](https://github.com/mttcn83/pico-scribe/releases/download/v1.1.0-preview.1/Pico-Scribe.zip), open **Pico Scribe.html** and select the included **Nano.bin**. Use **Open audio** to transcribe a recording or allow microphone access to dictate. Audio stays on the device. The ZIP includes the model. [SHA-256 checksums](SHA256SUMS)

## Run the CUDA engine

Use Windows x64, Python 3.12 and an NVIDIA GPU with compute capability 12.0. Keep each version in a separate directory.

```powershell
git clone --branch v1.1.0-preview.1 --depth 1 https://github.com/mttcn83/pico-scribe.git pico-scribe-preview
Set-Location pico-scribe-preview
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r runtime/requirements.txt
.\.venv\Scripts\python setup_model.py
.\.venv\Scripts\python runtime/nano.py recording.wav
```

For an app without CUDA, see the [SDK platform table](sdk/#platforms). Windows x64 passed CPU speech tests. Physical phone testing is pending.

[Training history](training/PROVENANCE.md) · [Changelog and rollback](CHANGELOG.md) · [Release checks](RELEASING.md) · [Privacy and security](SECURITY.md) · [Roadmap](ROADMAP.md)

## License


Original Pico Scribe contributions by [mttcn83](https://github.com/mttcn83) are licensed under [CC BY-NC 4.0](LICENSE). For noncommercial sharing, credit the project, link the license and mark changes.

Cohere’s original model and tokenizer remain under [Apache 2.0](licenses/Apache-2.0.txt). Existing rights in those files and third-party material are unchanged. See [notices and modifications](runtime/NOTICES.txt), [training sources](training/PROVENANCE.md) and [font licenses](runtime/studio/ASSETS.md). Pico Scribe is independent of Cohere.
