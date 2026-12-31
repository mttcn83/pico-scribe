# Using Pico Scribe v1.0.1

Pico Scribe uses one English model. For a microphone or a saved recording, [open Studio](https://mttcn83.github.io/pico-scribe/try/). For batch transcription and Python integration, start with [native setup](#native-setup).

| Environment | Requirements | How to start |
|---|---|---|
| Linux desktop | x86-64, Python 3.12 with venv or uv. Optional NVIDIA SM 12.0 GPU | [Desktop download](https://github.com/mttcn83/pico-scribe/releases/tag/desktop-v1.0.0) · [CLI and Python examples](pico_scribe/) |
| Web browser | CPU, WebAssembly SIMD, Web Audio, workers and enough memory for the model and audio | [Open Studio](https://mttcn83.github.io/pico-scribe/try/) |
| Offline browser | Same browser features, local HTML and file access | [Download the v1.0.1 ZIP](https://github.com/mttcn83/pico-scribe/releases/download/v1.0.1/Pico-Scribe.zip) |
| Benchmark kit | Windows x64. The CPU check works without a GPU. CUDA tests require compute capability 12.0 | [Extract and run](quickcheck/) |
| App SDK (experimental) | Prebuilt for Windows x64 and Android ARM64 (API 29+) | [Download and integrate](sdk/) |
| Native CLI and Python | Windows x64, Python 3.12, NVIDIA driver and compute capability **12.0** | [Install the native runtime](#native-setup) |

## Browser and microphone

1. In the hosted Studio, choose **Load model**. The first load transfers about 312 MB. Where browser storage permits, Studio can keep the verified model for later visits.
2. Choose **Open audio** to transcribe a file, or **Start recording** and allow microphone access. For reading practice, select a passage or paste your own.
3. Stop recording and wait for the final transcript. The live preview may change while you speak. Save any audio or text you want to keep before closing the tab.

For offline use, extract the entire ZIP and open **Pico Scribe.html** in your browser. Choose the included **Nano.bin** when prompted. Keep both files available while transcribing. After extraction you can remove the ZIP to save space. No Python installation or GPU is required for either browser workflow.

Imports are limited to ten minutes and 32 MiB per file. The browser must be able to decode the file. If your phone opens a static preview, use a full browser or the hosted Studio. If microphone access is blocked on a local page, use the HTTPS Studio or import a recording. Desktop browser results do not predict phone performance.

### Reading the live meters

**Speed** divides the unique audio duration processed in this take by time spent on recognition requests. Six seconds of audio processed in three seconds reads 2× real time. Overlapping previews count the audio once and include every request's processing time. Worker startup counts. Idle time and model download do not. This can differ from the [v1.0.0 file benchmark](BENCHMARKS.md).

**Wasm memory** shows the WebAssembly linear memory allocation. The rest of the browser, temporary buffers and the stored model are separate. **Server RAM** shows the Windows working set of the native Studio server. The server reading excludes GPU memory and the browser. A dash means no current reading is available.

## Native setup

The included CUDA binary targets **SM 12.0**. On Windows, check the driver and compute capability in PowerShell.

```powershell
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv
```

The tested machine reported an RTX 5060 Laptop GPU, driver 591.91 and compute capability 12.0. The native engine loads `nvcuda.dll` from the NVIDIA display driver and selects a GPU with that exact capability. The precompiled kernel requires neither the CUDA toolkit nor PyTorch. Use the browser on other devices.

With Git and 64-bit Python 3.12 installed, run the following in PowerShell.

```powershell
git clone --branch v1.0.1 --depth 1 https://github.com/mttcn83/pico-scribe.git
Set-Location pico-scribe
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r runtime/requirements.txt
.\.venv\Scripts\python.exe setup_model.py
```

The installer checks [release lengths and SHA-256 hashes](release.json), extracts `runtime/portable/Nano.bin`, installs `runtime/ranker.bin` and generates the local HTML. A matching existing model is reused. If a file fails verification, move it to a backup location before rerunning setup. Do not mix files from different releases.

For an offline installation with dependencies already present, put `Pico-Scribe.zip` and `ranker.bin` from the [same release](https://github.com/mttcn83/pico-scribe/releases/tag/v1.0.1) in one directory. Pass that directory to the installer.

```powershell
.\.venv\Scripts\python.exe setup_model.py --from-dir .\downloads
```

## Command line

Run from the repository root. Replace the sample paths with your recordings.

```powershell
.\.venv\Scripts\python.exe runtime/nano.py "voice memo.flac"
.\.venv\Scripts\python.exe runtime/nano.py "meeting.wav" "follow up.flac"
```

The CLI loads one transcriber per invocation and processes files in order. It prints each transcript and saves UTF-8 text beside the recording. The first command creates `voice memo.nano.txt`. Running it again creates `voice memo.nano-2.txt` and leaves the first transcript intact. A missing or unreadable recording reports an error, processing continues with the next file, and the command exits with status 1.

WAV and FLAC are good starting formats. The file reader downmixes channels and resamples to 16 kHz. For long recordings it searches for a low-energy boundary between 30 and 35 seconds, processes successive chunks and joins the text. A chunk with no detected speech can produce an empty transcript.

## Python

Save this as `transcribe.py` in the repository root. The native modules live in the source tree. Use a trusted checkout and construct one `Transcriber` for the entire batch.

```python
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "runtime"))
from nano import Transcriber

with Transcriber() as asr:
    for filename in sys.argv[1:]:
        recording = Path(filename)
        text = asr(recording)
        print(f"{recording.name}  {text}")
```

```powershell
.\.venv\Scripts\python.exe transcribe.py "voice memo.flac" "meeting.wav"
```

The Python API returns a string. It writes no transcript files. Keep calls sequential on the thread that created the transcriber. The `with` block releases the GPU resources and closes the ranking index, including on exceptions.

### Audio already in memory

For a single utterance, pass a one-dimensional array of finite, normalized float32 samples at **16,000 Hz**, up to **560,000 samples** (35 seconds). This example uses SoundFile to load a short mono clip. Replace the previous `with` block and keep its imports and runtime path setup.

```python
import soundfile as sf

samples, rate = sf.read(sys.argv[1], dtype="float32")
if rate != 16_000 or samples.ndim != 1 or len(samples) > 560_000:
    raise ValueError("Expected up to 35 seconds of mono 16 kHz audio")

with Transcriber() as asr:
    print(asr.transcribe_pcm(samples))
```

Use `asr(path)` when data needs resampling, downmixing or splitting. The PCM call assumes the correct sample rate. It rejects nonfinite samples and arrays with the wrong dimensions or excessive length. Silence can return `""`.

## Local Studio

After native setup, double-click **Pico Scribe.cmd** or run this command from the repository root.

```powershell
.\.venv\Scripts\python.exe runtime/studio_server.py
```

The server binds to `http://127.0.0.1:17840/` and opens the browser. Use `--no-open` to print the address without launching a tab or `--port 17841` if the default port is busy. Press **Ctrl+C** in the terminal to stop the server. Studio can fall back to its local WebAssembly worker if CUDA startup fails. The native CLI and Python API require a working CUDA engine.

## Check your results

- [Evaluate labeled recordings](evaluation/README.md) for raw and normalized word error rates on your own speech.
- [Read the model card](MODEL_CARD.md) for supported use, architecture and limitations.
- [Review the benchmarks](BENCHMARKS.md) and [Open ASR results](OPEN_ASR.md) before comparing machines or interpreting the speed figures.
