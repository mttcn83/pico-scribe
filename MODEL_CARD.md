# Pico Scribe v1.0.0

**Studio v1.0.1** packages this same model with [live speed and memory readings](USAGE.md#reading-the-live-meters). The weights, native ranking index and inference engines are unchanged. All benchmark results on this card were measured on v1.0.0.

Pico Scribe transcribes English speech locally. It uses one compact set of weights in a CPU browser engine and a Windows CUDA engine. It works with both recorded files and microphone input through Studio.

[Try Studio](https://mttcn83.github.io/pico-scribe/try/) · [CLI and Python examples](USAGE.md) · [Recognition accuracy](OPEN_ASR.md) · [Performance](BENCHMARKS.md)

## Model details

| Property | Specification |
|---|---|
| Task | Automatic speech recognition, English verbatim transcription |
| Base | [Cohere Labs Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/tree/d99838e261282b5198596c33d7a106ca66230ff0) |
| Input | Mono audio at 16 kHz, 128 mel bins. The file readers handle downmixing and resampling. |
| Output | One text transcript with predicted capitalization and punctuation |
| Encoder | 24 layers, hidden width 768, eight attention heads, 8× temporal subsampling |
| Decoder | Four autoregressive layers, hidden width 1,024, eight attention heads, 16,384 tokens, tied input and output embeddings |
| Weight format | Custom binary pack with 26 checksummed blocks shared by both engines |
| Native decoding | Eight-beam search and a memory-mapped English ranking index |
| Browser decoding | Four-beam search in WebAssembly SIMD on the CPU |

The [architecture configuration](runtime/metadata/config.json) describes the upstream network. The deployed [weight layout](runtime/native.json) omits the timestamp alignment head and all LoRA matrices. The two engines use different numerical kernels and decoding rules, so they can produce different words from the same audio.

## How the weights were prepared

The encoder quantization used activations from 320 LibriSpeech training recordings. Large encoder projections in layers 0–1 and 20–23 use five bits per weight. Layers 2–19 use four. Each group of 32 weights shares an FP16 scale. Large decoder matrices use signed eight-bit weights with FP32 row scales. Quantization can change individual predictions.

The native ranker uses [LibriSpeech language resources](https://www.openslr.org/11/) to select among candidate transcripts. It includes safeguards for repeated words and spoken fillers. The pack contains no recordings or reference transcripts. See the [source credits](runtime/NOTICES.txt) and [training notes](training/PROVENANCE.md). The [training tools](training/README.md) can fit and score separate research adapters. Neither deployed engine loads these checkpoints.

## Files

| File | Bytes | Purpose |
|---|---:|---|
| `Pico-Scribe.zip` | [See manifest](release.json) | Versioned offline Studio, compressed weights, instructions and notices |
| [`Nano.bin`](https://github.com/mttcn83/pico-scribe/releases/download/v1.0.1/Nano.bin) | 312,306,176 | Stable weights for the SDK, identical to the file in the offline ZIP. [Verify SHA-256](sdk/README.md#verify-the-stable-model) |
| `ranker.bin` | 18,635,962 | Additional native ranking data |

The installed native model files total **330,942,138 bytes**, excluding code, tokenizer, dependencies and caches. The archive already includes the weights. [Release metadata](release.json) records the expected length and SHA-256 of each file.

## Evaluation

| Question | Measured result | Scope |
|---|---|---|
| How often were words wrong? | **5.221% mean WER** | Native engine, seven public English splits, 69,884 inputs, equal weight per split |
| How fast was native transcription? | **177.76× real time** | Windows, RTX 5060 Laptop GPU, 256 short LibriSpeech files, one at a time |
| How much native memory was observed? | **327 MB RAM**, **270 MB VRAM** | Peak process working set and highest sampled dedicated GPU usage |
| How fast was browser inference? | **2.54× real time** | Desktop Brave with GPU acceleration disabled, two runs of 36 clips |

On the seven splits, stock Nano averaged 5.268% WER and full Cohere 2.0 averaged 4.538%. The paired 95% interval for the change from Nano included zero. Full Cohere had lower WER on all seven splits. Pico Scribe ranged from 1.620% on VoxPopuli to 8.514% on URGENT 2024. These are local regression measurements on previously evaluated data. No leaderboard submission was made.

See [Open ASR results](OPEN_ASR.md) for error counts, normalization, uncertainty and prior exposure. The [performance report](BENCHMARKS.md) covers timing boundaries, per-process memory and comparison engines. File throughput excludes startup and does not predict live caption latency. The browser ran on different recordings. Physical phone speed and memory remain unmeasured.

## Intended use and limits

Use Pico Scribe for draft transcripts, dictation, voice notes and reading practice. Keep the recording available for review. The passage shown in Studio is used to compare text after recognition. It never supplies words to the recognizer.

- **Speech conditions.** Background noise, overlapping speech, unfamiliar accents and quiet starts can cause omissions or substitutions. Review names, numbers and technical terms against the audio.
- **Live results.** Partial words may change as additional speech arrives. Voice detection can miss very short phrases. Pause and let Studio finish before copying a transcript.
- **Scope.** The supported output is English text. The released engines do not supply speaker labels, word timestamps or translation. A reading mismatch alone cannot establish that the reader made a mistake.
- **Privacy.** Inference runs on the device. The hosted page fetches application files and weights. The native Studio sends audio to a loopback process. The CLI saves plain-text transcripts beside the input files. Record with permission and protect the resulting files.

## Attribution and terms

Pico Scribe is an independent adaptation. The upstream Cohere model and tokenizer retain their [Apache 2.0 license](licenses/Apache-2.0.txt). Original Pico Scribe contributions are covered by [CC BY-NC 4.0](LICENSE). See the [notices](runtime/NOTICES.txt) for attribution, modifications and third-party terms.
