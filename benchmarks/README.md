# Reproduce the Pico Scribe benchmarks

For **v1.1.0-preview.1**, see the [matched measurements](../BENCHMARKS.md) and [preview reports](preview/). Use the same commands below with the preview tag and separate data and output folders. The original reports in this directory are pinned stable baselines. The GPU comparison and the English accuracy evaluation use different recordings and scoring rules. Studio v1.0.1 uses the v1.0.0 checkpoint. Its browser speed meter measures each take separately.

| Question | Where to look |
|---|---|
| Can I try this without using the command line? | [Windows benchmark kit](../quickcheck/) · extract the ZIP and double-click **Run benchmark.cmd** |
| How fast was each engine on the same audio? | [Preview timing report](preview/performance.json) · use `same_session_recheck` for the single Pico Scribe pass |
| How much did the timings vary? | [Matched timings](preview/timing.json) · [five engines](../BENCHMARKS.md#five-engines) |
| How often did the models miss words? | [Seven English datasets](../OPEN_ASR.md) · [preview error counts](preview/accuracy.json) |
| What went into each pass? | [File order and hashes](utterances.csv) · [checkpoint revisions](protocol.py) |
| How do I check the published results? | [Recorded fingerprints](preview/evidence.json) · [verification code](../verify_preview.py) |

## Check the checkout without a GPU

From the repository root, run these commands with Python 3.12. They use the standard library and require no model download.

```sh
python verify_preview.py
python -m unittest discover -s benchmarks/tests -v
```

The verifier checks that the source, inputs and reports match the recorded fingerprints. The tests also compare edit counts and model sizes between the two published sessions. To measure speed on your machine, [run the GPU comparison](#reproduce-the-measurement).

## Stable baseline on the same 256 files

Each model processed 1,796.62 seconds of English speech, one file at a time. All five rows below come from the original v1.0.0 session. The [preview session](../BENCHMARKS.md#five-engines) uses the same files. The Scribe row is `same_session_recheck` in the JSON. Latencies are milliseconds from starting a file read to receiving its complete transcript.

| Model | Speed | RTF | Mean ms | p50 ms | p95 ms | WER | Peak RAM MB | Sampled VRAM MB | Model MB |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Pico Scribe | 173.01× | 0.005780 | 40.564 | 35.243 | 74.763 | 2.739% | 327.08 | 270.25 | 330.94 |
| Cohere Transcribe 2.0 Nano | 25.47× | 0.039265 | 275.561 | 235.540 | 544.140 | 2.820% | 2,024.93 | 1,417.18 | 912.15 |
| Cohere Transcribe 2.0 | 11.53× | 0.086712 | 608.550 | 499.245 | 1,223.788 | 2.417% | 5,207.59 | 5,043.18 | 4,294.82 |
| Parakeet TDT 0.6B v2 | 43.90× | 0.022780 | 159.870 | 138.466 | 312.755 | 2.598% | 3,118.10 | 1,645.77 | 2,471.58 |
| Whisper large-v3 Turbo | 25.91× | 0.038596 | 270.869 | 238.568 | 492.440 | 4.330% | 3,364.97 | 2,012.77 | 1,617.82 |

The **177.76×** headline comes from two earlier Scribe passes on those same files. The 512 calls took 20.2145 seconds for 3,593.24 seconds of audio. RTF was 0.005626. Mean latency was 39.481 ms, p50 was 34.313 ms and p95 was 70.766 ms. Peak RAM was 326.68 MB and sampled peak VRAM was 270.25 MB. All 256 transcripts matched across all three Scribe passes. The headline excludes the later single pass.

Scribe made 136 word edits against 4,965 words. Stock Nano made 140, full Cohere 120, Parakeet 129 and Whisper 215. This small, previously used audiobook subset cannot establish a general accuracy advantage. See [the full accuracy results](../OPEN_ASR.md) for other recording conditions.

## Reproduce the measurement

For a guided run on Windows x64, use the [benchmark kit](../quickcheck/). It includes the original 257 recordings and verifies their hashes. Press **2** for the headline test or **3** for the full comparison. The manual procedure below starts from the upstream data shards.

The GPU run is optional. It targets Windows x64, an NVIDIA driver, a compute capability 12.0 GPU and Python 3.12. The test machine had an RTX 5060 Laptop GPU, an Intel Core i7-14650HX and Windows 11. We used PyTorch 2.14.1+cu130 and Transformers 5.27.1. The reference checkpoints total about 9.3 GB and the three dataset shards add about 1.15 GB before framework installation.

Run these PowerShell commands from a fresh checkout of [Pico Scribe](https://github.com/mttcn83/pico-scribe) at tag `v1.1.0-preview.1` for Latest or `v1.0.1` for Stable. Use a new data folder and a new results folder outside the checkout.

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.14.1
& $python -m pip install -r benchmarks/requirements.txt
& $python setup_model.py
& $python -m benchmarks models
& $python -m benchmarks prepare ..\scribe-data
& $python -m benchmarks verify ..\scribe-data
& $python -m benchmarks run ..\scribe-data ..\scribe-run
```

`models` fetches the four pinned reference checkpoints and checks all five models. Add `--offline` to `models` and `prepare` to use an existing Hugging Face cache. The timed workers run offline. Keep other GPU work idle and use the primary GPU. The full run starts 14 isolated processes, including two for the final Scribe repeat. It writes one JSON receipt per process and a final `performance.json`. The local receipts contain timings, public utterance IDs and transcript hashes. The aggregate includes no transcripts, audio or local paths.

The recorded two-pass native results and single-pass references were measured in separate sessions. The CLI repeats the same panel protocol in one invocation. Hardware, library versions, background tasks, clock speed and thermal conditions can change the figures.

### Audio and labels

[Utterance order and SHA-256 checksums](utterances.csv) identify each original FLAC and its stripped, lowercased reference text encoded in UTF-8 without a trailing newline. The first row is an unscored training-set warmup. Each timed panel contains 64 test-clean and 64 test-other files. The timed recordings span 71 speakers. All recordings are mono 16 kHz.

`prepare` reads the [OpenSLR LibriSpeech mirror](https://huggingface.co/datasets/openslr/librispeech_asr/tree/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1) at revision `71cacbfb7e2354c4226d01e70d77d5fca3d04ba1`. For manual retrieval, download the following files under a local folder, keeping their relative paths. Then run `python -m benchmarks prepare DATA --shards SHARD_FOLDER`. The [protocol](protocol.py) verifies each whole shard and every selected FLAC and label.

- [clean/train.100/0000.parquet](https://huggingface.co/datasets/openslr/librispeech_asr/resolve/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1/clean/train.100/0000.parquet) supplies only the warmup.
- [clean/test/0000.parquet](https://huggingface.co/datasets/openslr/librispeech_asr/resolve/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1/clean/test/0000.parquet) supplies the 128 test-clean recordings.
- [other/test/0000.parquet](https://huggingface.co/datasets/openslr/librispeech_asr/resolve/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1/other/test/0000.parquet) supplies the 128 test-other recordings.

LibriSpeech is credited to Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur. [OpenSLR 12](https://www.openslr.org/12/) distributes the corpus under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No recordings or transcripts are included here.

### Engines and scoring

Pico Scribe uses its native CUDA engine and ranking index. The references use their pinned Transformers generation settings, four PyTorch CPU threads and BF16 execution. Cohere uses English verbatim mode. Whisper uses English transcription. Checkpoint links pin the exact versions used.

| Reference | On-disk floating point precision |
|:--|:--|
| [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/tree/d99838e261282b5198596c33d7a106ca66230ff0) | BF16 |
| [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0/tree/e7a14c47621a0b2f905fe22e42f601ac0e218201) | BF16 |
| [Parakeet TDT 0.6B v2, Hugging Face conversion](https://huggingface.co/ai-and-i-project/parakeet-tdt-0.6b-v2-hf/tree/72a7290b5a7594bb7cdd109694d184d108c8a260) | FP32 |
| [Whisper large-v3 Turbo](https://huggingface.co/openai/whisper-large-v3-turbo/tree/41f01f3fe87f28c78e2fbf8b568835947dd65ed9) | FP16 |

- Each panel starts a fresh process and one untimed warmup. Timing includes file loading, feature extraction, detection and ranking where used, decoding and final text conversion. Reference workers synchronize CUDA before stopping the timer. Native calls return final CPU text. Initialization, saving, scoring and the user interface are excluded.
- Speed is total audio duration divided by total measured time. Real-time factor (RTF) is the reciprocal, so lower is better. The mean weights every file equally. Percentiles interpolate linearly between sorted file times at rank `(n − 1) × p`. These are complete-file timings. Live speech also incurs capture, endpoint detection and display delays.
- Peak RAM is the Windows process working-set high water mark including startup. The [dedicated GPU sampler](gpu_memory.py) reads the Windows per-process counter after loading, after warmup and after every file. All 130 readings per panel are required. Sampling can miss short spikes. RAM and VRAM peaks need not coincide.
- Decimal MB means 1,000,000 bytes. Model storage counts the serialized checkpoint plus the native ranking index, excluding dependencies, tokenizers, code, UI and caches. Scribe's packed weights occupy 312,306,176 bytes and its ranking index occupies 18,635,962 bytes.
- WER sums insertions, deletions and substitutions per file, then divides by the total reference words. Lowercase ASCII letters, digits and apostrophes are kept. Other characters become spaces. Repeat passes must match transcripts exactly and count once for WER. References enter the scorer after inference.

## Regression checks

Pass the baseline first and the new run second. The first command checks timing, memory, storage and the LibriSpeech word errors. The second also checks an independently generated Open ASR report. The GPU run alone does not produce `accuracy.json`.

```powershell
python -m benchmarks compare benchmarks/performance.json ..\scribe-run\performance.json
python -m benchmarks compare benchmarks/performance.json ..\scribe-run\performance.json --accuracy benchmarks/accuracy.json ..\scribe-run\accuracy.json
```

The checker exits nonzero for missing models, mismatched hardware or runtime, changed panel or denominator, invalid measurements, or any measured regression. Throughput must not fall. RTF, latency, memory, storage and word errors must not increase. Each model, the separate single-pass check and every supplied accuracy split are checked individually. A small timing fluctuation can fail this strict test. Recheck under controlled conditions and retain the original result. For a different machine, generate a local baseline on the same machine before testing a change.
