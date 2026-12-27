# Pico Scribe v1.1.0-preview.1

**Latest preview** · English automatic speech recognition · [Stable v1.0.1](https://github.com/mttcn83/pico-scribe/releases/tag/v1.0.1)

This encoder fine-tune runs locally on recorded speech and microphone input. The native Windows CUDA engine, browser and CPU library share one set of model weights. Their decoding and numerical kernels differ.

[Offline Studio](https://github.com/mttcn83/pico-scribe/releases/download/v1.1.0-preview.1/Pico-Scribe.zip) · [CPU SDK](sdk/) · [Windows benchmark kit](quickcheck/) · [CLI and Python](USAGE.md)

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

The preview updates selected BF16 encoder parameters over 180 steps using LibriSpeech, VoxPopuli, FLEURS, AMI and constructed pairs. The bridge and decoder are frozen. After rounding, 267,871 stored values changed. [Training procedure](training/PROVENANCE.md) · [Credits and changes](runtime/NOTICES.txt)

## Files and hardware

| File | Bytes | Use |
|:--|--:|:--|
| [Nano.bin](https://github.com/mttcn83/pico-scribe/releases/download/v1.1.0-preview.1/Nano.bin) | 312,306,176 | Shared model, included in the ZIP |
| [ranker.bin](https://github.com/mttcn83/pico-scribe/releases/download/v1.1.0-preview.1/ranker.bin) | 16,564,510 | Additional CUDA ranking index |
| [Pico-Scribe.zip](https://github.com/mttcn83/pico-scribe/releases/download/v1.1.0-preview.1/Pico-Scribe.zip) | 287,003,353 | Offline Studio with weights, licenses and instructions |

Native model data totals 328,870,686 bytes. Allow extra space for dependencies and working memory. Check files against [release.json](release.json) before installation.

- **CUDA** requires Windows x64, an NVIDIA driver and compute capability 12.0 for the supplied kernel. Tested on an RTX 5060 Laptop GPU with Python 3.12.
- **Browser** requires WebAssembly SIMD, workers, local file access and Web Audio. Microphone permission depends on the browser. Use a file if the browser denies local microphone access.
- **Native CPU SDK** needs no Python or CUDA. Windows x64 passed CPU speech tests. The remaining desktop and Android binaries passed build checks. Swift package source is included. Device testing remains open. [SDK support](sdk/#platforms)

## Evaluation

Mean word error rate was **5.203%** for Latest and **5.221%** for Stable. Across 1,548,677 reference words, Latest made 135 fewer word errors. Compared with Stable, the preview lost ground on AMI (+33), GigaSpeech (+46), VoxPopuli (+1). Stock Nano averaged 5.268% and full Cohere averaged 4.538%. The paired 95% interval for the change from Stable includes zero. These local regression results cover 69,884 recordings across seven previously evaluated splits. [Error counts and uncertainty](OPEN_ASR.md)

The matched four-pass CUDA run measured 176.77× real time, 308.65 MB peak process RAM and 270.23 MB sampled GPU memory. On a separate 24-clip panel, the browser worker reached 2.09× on two laptop efficiency cores. These are file measurements. Physical phone performance and live caption delay remain unmeasured. [Benchmark protocol](BENCHMARKS.md)

## Intended use and limits

Use Pico Scribe for draft transcripts, dictation, voice notes and reading practice. Keep the recording available for review. The passage shown in Studio is used to compare text after recognition. It never supplies words to the recognizer.

- **Speech conditions.** Background noise, overlapping speech, unfamiliar accents and quiet starts can cause omissions or substitutions. Review names, numbers and technical terms against the audio.
- **Live results.** Partial words may change as additional speech arrives. Voice detection can miss very short phrases. Pause and let Studio finish before copying a transcript.
- **Scope.** The supported output is English text. The released engines do not supply speaker labels, word timestamps or translation. A reading mismatch alone cannot establish that the reader made a mistake.
- **Privacy.** Inference runs on the device. The hosted page fetches application files and weights. The native Studio sends audio to a loopback process. The CLI saves plain-text transcripts beside the input files. Record with permission and protect the resulting files.

## Attribution and terms

Pico Scribe is an independent adaptation. The upstream Cohere model and tokenizer retain their [Apache 2.0 license](licenses/Apache-2.0.txt). Original Pico Scribe contributions are covered by [CC BY-NC 4.0](LICENSE). See the [notices](runtime/NOTICES.txt) for attribution, modifications and third-party terms.
