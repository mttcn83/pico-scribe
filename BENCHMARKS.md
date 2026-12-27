# Performance of Pico Scribe v1.1.0-preview.1

[Run the Windows benchmark kit](quickcheck/) · [Reproduce the command-line test](benchmarks/README.md#reproduce-the-measurement) · [Seven-split accuracy](OPEN_ASR.md)

All CUDA results below use an RTX 5060 Laptop GPU, an Intel Core i7-14650HX and Windows 11. One panel has 128 LibriSpeech files. A pass covers two panels and 1,796.62 seconds of audio. Half the recordings are from test-clean and half from test-other.

## Stable and Latest

Four passes per version, interleaved in two mirrored cycles. Each version made 1,024 timed calls. Both made 136 word errors over the same 4,965 reference words, with nine different transcripts among 256 files.

| Version | Speed | RTF | Median ms | p95 ms | RAM MB | VRAM MB | Files MB | WER |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Stable | 177.46× | 0.005635 | 33.74 | 71.65 | 325.88 | 270.25 | 330.94 | 2.739% |
| Latest | 176.77× | 0.005657 | 34.59 | 70.20 | 308.65 | 270.23 | 328.87 | 2.739% |

Latest used 17.23 MB less peak process RAM and took 0.16 seconds longer across four passes. The small GPU memory and speed differences may vary between runs. The promotion check records any loss. [Matched run](benchmarks/preview/timing.json)

## Five engines

A separate invocation of `python -m benchmarks run` timed each reference once and repeated Pico Scribe. The table uses one pass per engine. The initial two Pico Scribe passes measured 162.01×. All three native passes returned identical transcripts. CPU scoring of the seven-split comparison overlapped part of this session. Use the separate four-pass run for the comparison with Stable.

| Engine | Speed | RTF | Median ms | p95 ms | RAM MB | VRAM MB | Files MB | WER |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Pico Scribe | 181.14× | 0.005521 | 33.12 | 73.07 | 309.01 | 270.23 | 328.87 | 2.739% |
| Cohere Transcribe 2.0 Nano | 22.32× | 0.044806 | 274.86 | 596.92 | 1,997.92 | 1,417.18 | 912.15 | 2.820% |
| Cohere Transcribe 2.0 | 11.93× | 0.083809 | 526.16 | 1141.44 | 5,189.98 | 5,043.18 | 4,294.82 | 2.417% |
| Parakeet TDT 0.6B v2 (HF conversion) | 53.85× | 0.018571 | 113.98 | 239.58 | 3,102.11 | 1,645.77 | 2,471.58 | 2.598% |
| Whisper large-v3 Turbo | 28.48× | 0.035118 | 232.22 | 372.90 | 3,348.76 | 2,012.77 | 1,617.82 | 4.330% |

All panels used one file at a time and a fresh process with a warmup. Timing includes file loading, features, decoding and text conversion. Startup, scoring, UI and saving were excluded. The custom CUDA engine performs detection and ranking. The four references ran in Transformers with BF16 inference. This compares complete implementations. It does not isolate model architecture.

RTF is processing time divided by audio time. Speed is its reciprocal. RAM is the process peak working set. VRAM is sampled dedicated GPU usage and can miss brief spikes. File sizes include weights and the Pico Scribe ranking index. All MB are decimal. [Five-engine measurements](benchmarks/preview/performance.json)

## Offline browser

Headless Brave ran the offline WebAssembly worker on 12 LibriSpeech and 12 VoxPopuli recordings totaling 192.87 seconds. Each run restricted the renderer to one or two efficiency cores on the same laptop. GPU acceleration and network access were disabled. Both browsers used the same clip order. We alternated which version went first on each clip. A native accuracy run was active at the same time, so the numbers can vary with system load.

| CPU cores | Version | Inference | Wall speed | Median per clip | Peak renderer | Errors / 506 |
|--:|:--|--:|--:|--:|--:|--:|
| 1 | Stable | 1.54× | 1.46× | 4.352 s | 251.75 MB | 30 |
| 1 | Latest | 1.94× | 1.83× | 3.113 s | 254.18 MB | 29 |
| 2 | Stable | 1.60× | 1.52× | 4.327 s | 253.62 MB | 30 |
| 2 | Latest | 2.09× | 1.95× | 3.352 s | 254.82 MB | 29 |

Inference starts at the Transcribe action and ends when the result is ready. Wall time includes automation overhead for that action. Model selection and audio decoding are outside both intervals. We timed the worker through `Nano.html` and verified the same worker in the packaged Studio. The renderer peak is the largest Windows renderer working set, distinct from Studio's WebAssembly memory reading. The smaller panel uses lowercase word alignment with punctuation removed except apostrophes. These figures do not measure phone hardware. [Browser report](benchmarks/preview/browser.json)

## Live replay

On 51 variants of 12 human recordings with 1,064 reference words, the CUDA preview made 30 errors from files and 31 in simulated live input. The longest visible word run was two. Ten synthetic cases produced zero final word errors, with 44 interim revisions. Two silent controls produced no words. These are replay tests. A physical microphone and sustained phone use remain untested. [Replay counts](benchmarks/preview/checks.json)
