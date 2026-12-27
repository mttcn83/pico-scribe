# Pico Scribe performance

**[Download the Windows x64 benchmark kit](https://github.com/mttcn83/pico-scribe/releases/download/v1.0.1/Pico-Scribe-Benchmarks-Windows-x64.zip)**. Extract it, open **Run benchmark.cmd** and press **2** for the two-pass timing below or **3** for the five-model table. Both need an NVIDIA GPU with compute capability 12.0. [Instructions and sample sizes](quickcheck/)

The native CUDA engine processed **3,593.24 seconds of audio in 20.21 seconds**, or **177.76× real time**. This two-pass measurement covers 512 file transcriptions with the model loaded. RTF was 0.005626 and median latency was 34.31 ms per file.

## Matched comparison

All five engines ran in one session, once each on the same 256 files. The native engine returned the same 256 transcripts as in both passes above. All measurements below use that single pass per engine.

| Engine | Speed | Peak RAM | Sampled VRAM | Model files | WER |
|:--|--:|--:|--:|--:|--:|
| **Pico Scribe** | **173.01×** | **327 MB** | **270 MB** | **331 MB** | **2.739%** |
| Cohere Transcribe 2.0 Nano | 25.47× | 2,025 MB | 1,417 MB | 912 MB | 2.820% |
| Cohere Transcribe 2.0 | 11.53× | 5,208 MB | 5,043 MB | 4,295 MB | 2.417% |
| Parakeet TDT 0.6B v2 | 43.90× | 3,118 MB | 1,646 MB | 2,472 MB | 2.598% |
| Whisper large-v3 Turbo | 25.91× | 3,365 MB | 2,013 MB | 1,618 MB | 4.330% |

### Time to final text

| Engine | RTF | Mean | Median | p95 |
|:--|--:|--:|--:|--:|
| Pico Scribe | 0.005780 | 40.56 ms | 35.24 ms | 74.76 ms |
| Cohere Transcribe 2.0 Nano | 0.039265 | 275.56 ms | 235.54 ms | 544.14 ms |
| Cohere Transcribe 2.0 | 0.086712 | 608.55 ms | 499.25 ms | 1,223.79 ms |
| Parakeet TDT 0.6B v2 | 0.022780 | 159.87 ms | 138.47 ms | 312.75 ms |
| Whisper large-v3 Turbo | 0.038596 | 270.87 ms | 238.57 ms | 492.44 ms |

Real-time factor (RTF) is total processing time divided by total audio duration. Lower values indicate faster processing. Speed is the reciprocal. The latency distribution measures wall time from opening a file to receiving the transcript. The 95th percentile (p95) is the time within which 95% of files finished. Microphone endpoint latency also depends on speech detection and pauses.

[Run the benchmark](benchmarks/README.md) · [File manifest](benchmarks/utterances.csv) · [Reference revisions and measurements](benchmarks/performance.json)

## How we measured

- One NVIDIA GeForce RTX 5060 Laptop GPU and an Intel Core i7-14650HX on Windows 11, batch size one. Every model saw the same 256 LibriSpeech files from 71 speakers in the same order, split into two groups of 128. Each group used a fresh process.
- The primary Pico Scribe measurement combines two passes. Reference models ran once each. A separate Pico Scribe repeat in the reference session gave **173.01×** with 327.08 MB peak RAM and 270.25 MB sampled peak VRAM. All 256 transcripts matched the earlier passes.
- We timed file reading and decoding through to the final text, excluding initialization, a warmup file, saving and the Studio UI. We divided total audio duration by total elapsed time. The two native passes processed 3,593.24 seconds in 20.21 seconds.
- RAM includes startup. Dedicated GPU usage was sampled after loading, warmup and each file. Short spikes can be missed. The peaks need not occur simultaneously.
- Reference models ran in Transformers in BF16. Storage reflects the actual checkpoint files. Cohere shipped BF16 weights, the Parakeet v2 HF conversion used FP32 on disk and Whisper used FP16. Storage excludes tokenizers, code, dependencies and caches. The 287 MB ZIP contains the browser model, offline Studio and license files. The native ranking file is a separate download.
- These numbers compare complete implementations. Batching, hardware, kernels and different quantization can change the results.

[Machine-readable measurements](benchmarks/performance.json) · [Local evaluation tools](evaluation/README.md)

## Word errors on the timing recordings

The timing set contains 4,965 normalized words. This diagnostic uses simpler normalization than Open ASR. The same clips count only once in this table.

| Engine | Word edits | Word error rate |
|:--|--:|--:|
| Pico Scribe | 136 | 2.739% |
| Cohere Transcribe 2.0 Nano | 140 | 2.820% |
| Cohere Transcribe 2.0 | 120 | 2.417% |
| Parakeet TDT 0.6B v2 | 129 | 2.598% |
| Whisper large-v3 Turbo | 215 | 4.330% |


## Replication with the published CLI

We repeated the five-engine benchmark on the same laptop with the [public commands](benchmarks/README.md). All five word edit counts, model sizes and reference word counts matched. Here are the observed differences between runs.

| Engine | First run | Repeat | Repeat RAM | Repeat VRAM | Repeat WER |
|:--|--:|--:|--:|--:|--:|
| Pico Scribe, two passes | 177.76× | 171.07× | 328.48 MB | 270.25 MB | 2.739% |
| Pico Scribe, one pass | 173.01× | 176.43× | 328.00 MB | 270.25 MB | 2.739% |
| Cohere Transcribe 2.0 Nano | 25.47× | 24.26× | 2,024.24 MB | 1,417.18 MB | 2.820% |
| Cohere Transcribe 2.0 | 11.53× | 12.53× | 5,205.34 MB | 5,043.18 MB | 2.417% |
| Parakeet TDT 0.6B v2 (HF conversion) | 43.90× | 51.46× | 3,119.71 MB | 1,645.77 MB | 2.598% |
| Whisper large-v3 Turbo | 25.91× | 27.25× | 3,365.82 MB | 2,012.77 MB | 4.330% |

The [strict comparator](benchmarks/compare.py) flagged differences in timing and memory, including between runs of the same checkpoint. It has no tolerance for run-to-run variation. No inference change was introduced between the measurements. The first run remains the recorded baseline. The [replication data](benchmarks/replication.json) includes every measured aggregate, including latency and RTF.

## Browser

On desktop Brave with GPU acceleration disabled, two runs over 36 distinct clips each gave 2.54× real time for inference and 2.34× including surrounding work. The largest single renderer peak was 257.50 MB. A separate forced-compatibility and retry test reached 282.85 MB. These measurements exclude other browser processes. The browser ran in a phone-sized viewport under concurrent native CUDA work. We did not measure a physical phone.

[Seven public English Open ASR splits](OPEN_ASR.md) cover 69,884 inputs scored separately. No results were submitted to a leaderboard.
