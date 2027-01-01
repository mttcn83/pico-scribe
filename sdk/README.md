# Pico Scribe native app SDK (experimental)

The SDK is experimental on all platforms. Its API may change. Test on your target hardware before shipping.

## Use a prebuilt library

1. Extract the [experimental SDK ZIP](https://github.com/mttcn83/pico-scribe/releases/download/v1.0.1/Pico-Scribe-SDK-Experimental-c3aba01.zip) ([SHA-256](https://github.com/mttcn83/pico-scribe/releases/download/v1.0.1/Pico-Scribe-SDK-Experimental-c3aba01.zip.sha256)). It includes both libraries, the C header and the Android Java binding.
2. Download [Nano.bin](https://github.com/mttcn83/pico-scribe/releases/download/v1.0.1/Nano.bin) and [verify it](#verify-the-stable-model) before copying it into your app's private storage. If you have the v1.0.1 offline ZIP, its `Nano.bin` is identical.
3. On **Windows x64**, load `windows-x64/pico_scribe.dll` and include `native/pico_scribe.h`. On **Android ARM64** with minSdk 29+, merge the contents of `android/` into `app/src/main/`. Keep the folder structure. You can skip the generation and compiler commands below.

For a quick Windows test without writing code, [download the benchmark kit](https://github.com/mttcn83/pico-scribe/releases/download/v1.0.1/Pico-Scribe-Benchmarks-Windows-x64.zip), extract it, open **Run benchmark.cmd** and press **1**.

Transcribe short English utterances in a native app. The SDK builds the portable recognizer as C11 with a C ABI. It uses the same `Nano.bin` as the browser, runs offline, and has no Python, browser or CUDA dependency at runtime. The [CUDA benchmarks](../BENCHMARKS.md) apply to a separate engine.

## Verify the stable model

The v1.0.1 model is 312,306,176 bytes. The preview uses the same filename and size with different weights. Compare the SHA-256 with the `Nano.bin` entry in the [stable checksums](https://github.com/mttcn83/pico-scribe/releases/download/v1.0.1/SHA256SUMS).

```text
e04e5a620a9a0221a4cc705612fee4c48c8a457712b6fafc17f7c75d85d5abd9
```

On Linux, run `sha256sum Nano.bin`. On macOS, use `shasum -a 256 Nano.bin`. In PowerShell, use `Get-FileHash Nano.bin -Algorithm SHA256`.

## Get the weights from a source checkout

With Python 3.11 or later, run this from the root of the current `main` checkout.

```sh
python setup_model.py --sdk-only
```

This installs just `runtime/portable/Nano.bin` and verifies its size and SHA-256 against [release.json](../release.json). It reuses a verified copy and refuses to overwrite different weights. For an offline install, add `--from-dir PATH` pointing to a directory containing `Nano.bin`. No HTML build or CUDA index is needed for the native library.

Install the verified file in private app storage. Check its SHA-256 against the pinned manifest after any download or update. The inference call checks file size and reads, **not authenticity**. Use only a trusted model, and keep it unchanged during a call.

## Android · Kotlin or Java

For ARM64 apps with minSdk 29 or later, point the build at an installed Android NDK (tested build target r27d).

```sh
python sdk/generate.py dist/sdk --android-ndk "$ANDROID_NDK_HOME"
```

Copy the generated `dist/sdk/java/dev/picoscribe/PicoScribe.java` and `dist/sdk/jniLibs/arm64-v8a/libpico_scribe.so` into the same relative paths under `app/src/main/`. Keep the Java package and native names. If you shrink code, add `-keep class dev.picoscribe.PicoScribe { *; }` to your R8 rules.

```kotlin
import dev.picoscribe.PicoScribe
import java.io.File

// Call from a worker thread with one utterance of 16 kHz mono PCM.
fun transcribe(filesDir: File, pcm: FloatArray): String =
    PicoScribe.transcribe(File(filesDir, "Nano.bin"), pcm)
```

The binding throws `IllegalArgumentException` for invalid input and `IllegalStateException` for model, busy or decoding errors. It does no microphone capture or network access.

### What runs on the phone

The Android build tries [NNAPI](https://developer.android.com/ndk/guides/neuralnetworks) accelerators (NPU or DSP), then GPUs, for the encoder feed-forward projections. It reuses two graph shapes within an utterance. Devices must accept FP32 fully connected operations with weights supplied at execution time. On unsupported devices, failed calls or failed numerical spot checks, the SDK falls back to native SIMD. Feature extraction, attention and decoding always run on CPU.

`PicoScribe.lastOffload()` reports a bit mask for the last successful call. Zero means CPU only. Check `PicoScribe.ACCELERATOR` and `PicoScribe.GPU` for projections that completed on each device class. The accelerator flag alone cannot identify a specific NPU.

Android deprecated NNAPI in Android 15. Driver availability varies, and transferring weights can cost more than the compute saved. Hardware offload is experimental. Test speed, accuracy, memory and battery life on your target devices. No phone performance numbers have been established.

## Native C or C++

Generate `pico_scribe.c` and `pico_scribe.h` and compile the C file once with Clang. Use a little-endian target with 128-bit vector operations. Fast math can produce empty transcripts and is rejected at build time.

```sh
python sdk/generate.py dist/sdk
clang -std=c11 -O3 -fno-strict-aliasing -ffp-contract=off -fno-math-errno \
  -fPIC -shared dist/sdk/pico_scribe.c -lm -o dist/libpico_scribe.so
```

On Windows with LLVM-MinGW, use `clang -std=c11 -O3 -fno-strict-aliasing -ffp-contract=off -fno-math-errno -DPICO_SCRIBE_BUILD_DLL -shared dist/sdk/pico_scribe.c -o dist/pico_scribe.dll`. For an Android API 29+ build from C source, also link `neuralnetworks`.

```c
#include "pico_scribe.h"
#include <stdio.h>

int recognize(const char *model, const float *pcm, size_t samples) {
    char text[PICO_SCRIBE_TEXT_BYTES];
    int status = pico_scribe_transcribe(model, pcm, samples, text, sizeof text);
    if (status == PICO_SCRIBE_OK) puts(text);
    return status;
}
```

- Pass a local file path and **480–256,000** finite mono float samples in `[-1, 1]` at 16 kHz (30 ms to 16 s). Split long recordings at speech pauses. The caller handles resampling and voice activity detection.
- A call blocks until the final UTF-8 transcript is ready. Schedule one call at a time off the UI thread. Concurrent calls return `PICO_SCRIBE_BUSY`. The [header](pico_scribe.h) defines all return codes.
- The engine reads packed layers into a shared workspace. It rereads the weights each call, so storage speed and the OS file cache matter. The workspace remains allocated while the library is loaded. No second model file or CUDA ranking index is required.

## Verify an integration

Run `python sdk/test.py dist/libpico_scribe.so` for ABI and invalid-input checks. To check speech, install NumPy and SoundFile, then add `--clips /path/to/flac-directory --model /path/to/Nano.bin`. The test checks the model and three [pinned recordings](../benchmarks/utterances.csv) against their hashes and compares normalized words with the references. Use files named `1320-122617-0027.flac`, `260-123288-0006.flac` and `8280-266249-0017.flac`. These are regression fixtures, not a WER benchmark.

## Distribution

Pico Scribe contributions are [CC BY-NC 4.0](../LICENSE). The upstream [Apache 2.0 license](../licenses/Apache-2.0.txt) and [notices](../runtime/NOTICES.txt) remain in effect. Include license and attribution files with distributions. The project grant covers noncommercial use.
