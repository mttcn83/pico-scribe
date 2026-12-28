# Pico Scribe GGUF beta 1

Two English speech recognizers for local file transcription. Both files use GGUF v3 with Pico-specific tensor layouts. Use the runtime in this release. General text generation runners and whisper.cpp cannot load these layouts. Stable and Latest are unchanged.

| Download | Bytes | Contents |
| --- | ---: | --- |
| Pico-Scribe.gguf | 312,532,608 | The v1.0.1 CPU SDK model, stored in 26 original mixed-precision banks |
| Pico-Scribe-Large.gguf | 2,137,798,048 | The full Cohere Transcribe 2.0 encoder and decoder with tiled 8-bit weights |
| Pico-GGUF-runtime.zip | | Python CLI, Linux x86-64 libraries, source, tests and license texts |

Download [the beta assets](https://github.com/mttcn83/pico-scribe/releases/tag/v1.1.0-gguf.beta.1) and SHA256SUMS. Keep the model files outside the runtime folder. Use the exact model names. In the download directory, verify the files you downloaded, then extract the runtime.

```sh
sha256sum -c --ignore-missing SHA256SUMS
unzip Pico-GGUF-runtime.zip -d pico-runtime
cd pico-runtime
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.5.5 soundfile==0.14.0 soxr==1.2.0
python -m gguf_asr transcribe ../Pico-Scribe.gguf recording.wav
```

For Large, install CPU PyTorch and the additional packages in the same environment. No model or processor downloads are needed at inference.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0+cpu
python -m pip install -r gguf_asr/requirements.txt
python -m gguf_asr transcribe ../Pico-Scribe-Large.gguf recording.wav
```

The bundled libraries were built for 64-bit Linux on x86. To build from the tag checkout, or to replace the libraries on another compatible Linux system with a C11 compiler, GCC with OpenMP and Python 3.12, run `python -m gguf_asr build`. Large selects the CPU library when AVX-VNNI is available. It otherwise uses a slower tensor implementation. No Windows, phone or GPU performance has been established for these GGUF builds.

## Python

```python
from pathlib import Path
from gguf_asr.__main__ import clips, load

engine = load(Path("../Pico-Scribe-Large.gguf"))
for audio in clips(Path("recording.wav")):
    if audio.any():
        print(engine.transcribe(audio))
```

Use one call at a time. The common file reader downmixes and resamples to 16 kHz, then divides long files near quiet points at 14–16 seconds. The direct interface accepts mono float32 arrays in the range −1 to 1. Use 480–256,000 samples per call for either model. Use audio formats supported by the local libsndfile installation. Check names, numbers and phrase boundaries against the original audio. Speech across a cut may be lost, and noise can produce false words. Neither model offers word alignment in this beta.

## Large model card

Pico Scribe Large uses the [full Cohere Transcribe 2.0 weights](https://huggingface.co/CohereLabs/cohere-transcribe-2.0/tree/e7a14c47621a0b2f905fe22e42f601ac0e218201). The encoder has 48 layers, width 1,280, eight attention heads, convolution modules and eightfold subsampling. The autoregressive decoder has eight layers, width 1,024 and a shared 16,384-token input and output vocabulary. The beta uses English verbatim decoding. Its original upstream vocabulary is multilingual. Other languages are outside the tested interface.

The converter drops the alignment head, stores one vocabulary matrix, and scales each linear and pointwise output channel independently. I8 tensors group 16 output channels and four inputs per tile. The loader maps these tiles directly into the CPU process. Input rows are quantized dynamically. Small floating-point parameters retain BF16 storage. This conversion is lossy. No fine-tuning of the full speech weights is claimed. See [NOTICE.txt](NOTICE.txt) for licensing and attribution.

## CPU comparison

One i7-14650HX laptop, Fedora Linux, six pinned performance cores, CPU only. Both processes use PyTorch 2.16.0+cpu and Transformers 5.27.1 with the same English prompt, greedy generation and normalization. The stock baseline loads the upstream BF16 checkpoint in FP32 for CPU inference. Large uses the AVX-VNNI implementation. Measurements include feature extraction, recognition and text decoding. Model setup and audio file reading are outside the timer. Process RSS includes the Python runtime and model loading.

| Measurement | Full Cohere 2.0 | Pico Scribe Large |
| --- | ---: | ---: |
| Weights on disk | 4,294,823,566 bytes | 2,137,798,048 bytes |
| Speed | 4.46× real time | 11.25× real time |
| Real-time factor | 0.2243 | 0.0889 |
| Median file latency | 1,147 ms | 443 ms |
| 95th percentile latency | 3,084 ms | 1,285 ms |
| Peak process RSS | 13.56 GB | 2.78 GB |
| Median RSS after a file | 13.42 GB | 2.67 GB |
| Word errors | 5 / 547 | 5 / 547 |

The screen uses the first eight clips per split and panel of the pinned LibriSpeech manifest, 32 files totaling 195.23 s. The same files were run twice in separate processes, in A–B–B–A order with one unscored warmup per process. WER was 0.91% on this small sample for both engines. That tie gives no evidence of an accuracy advantage. No GPU or full Open ASR score is reported here. Timing varied across passes. See [cpu.json](cpu.json) for both runs. The GGUF includes processor metadata. The upstream weight size counts the checkpoint alone.

## Reproduce

Set DATA to a directory containing the verified FLAC and TXT files in `benchmarks/utterances.csv`. Set STOCK to a local copy of the pinned upstream repository. From the root of the extracted kit or source tree, after building the libraries, run the following under Bash.

```bash
python -m unittest gguf_asr.test_large
python -m gguf_asr.test_nano ../Pico-Scribe.gguf /path/to/Nano.bin "$DATA"
mkdir paired
for run in a1 b1 b2 a2
do
  case "$run" in
    a*) args=("$STOCK" --stock) ;;
    b*) args=(../Pico-Scribe-Large.gguf) ;;
  esac
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 taskset -c 0,2,4,6,8,10 python -m gguf_asr.bench "${args[@]}" "$DATA" "paired/pair-$run.jsonl"
done
python -m gguf_asr.report paired
```

Use the same physical cores for each invocation. To convert both checkpoints locally, use the v1.0.1 SDK file and the exact upstream revision above with all tokenizer and configuration files.

```sh
python -m gguf_asr.nano convert /path/to/Nano.bin Pico-Scribe.gguf
python -m gguf_asr.convert "$STOCK" Pico-Scribe-Large.gguf
```

The loader accepts only the beta hashes. Archive previous files before testing another tag. The stable installer and Studio use their existing format.
