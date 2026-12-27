# Pico Scribe native SDK

The native library transcribes short English utterances on the CPU. It runs offline with a single [verified weight file](../release.json). Apps need no Python interpreter, WebView, CUDA runtime or ranking index. The [CUDA engine results](../BENCHMARKS.md) describe a different decoder.

[Android guide](ANDROID.md) · [Apple package](apple/README.md) · [C API](pico_scribe.h)

## Use a prebuilt library

1. Extract the [v1.1.0-preview.1 SDK](https://github.com/mttcn83/pico-scribe/releases/download/v1.1.0-preview.1/Pico-Scribe-SDK-v1.1.0-preview.1.zip) ([SHA-256](https://github.com/mttcn83/pico-scribe/releases/download/v1.1.0-preview.1/Pico-Scribe-SDK-v1.1.0-preview.1.zip.sha256)). It contains desktop binaries, the Android binding with four JNI libraries, the generated C source and a Swift package.
2. Extract [Pico-Scribe.zip](https://github.com/mttcn83/pico-scribe/releases/download/v1.1.0-preview.1/Pico-Scribe.zip) separately. Verify `Nano.bin` against the SDK's `release.json`. This preview requires the 312,306,176-byte model with SHA-256 `73941882c863079f08654ec5cdd3a92f7ec281b08e2574b0b23de0189dfa725b`. Keep it separate from stable weights.
3. On desktop, link the library for your platform and include `native/pico_scribe.h`. On Android, copy the contents of `android/` into `app/src/main/`. On Apple platforms, add `apple/` as a local Swift package. See the platform guides for integration details.

## Platforms

| Target | Integration | Preview validation |
|---|---|---|
| Windows x64 | DLL, C or C++ | Passed ABI and three pinned speech checks, including PCM16 and Unicode model paths |
| Linux x86-64 | Shared library, C or C++ | Cross-compiled. Speech checks pending on this target |
| Android API 21+ | Kotlin or Java via JNI, C or C++ | Four ABI builds passed ELF checks. Device tests pending |
| Windows ARM64, Linux ARM64 | Cross-compiled libraries | Built only |
| macOS Intel and Apple silicon | Dynamic library or local Swift package | Cross-compiled C library |
| iOS 15+ and simulator | Local Swift package | Source included. Apple toolchain and device tests pending |

The **C ABI v1** is the compatibility boundary. Within v1, the function signatures, existing status codes, sample formats, length limits and buffer ownership in [pico_scribe.h](pico_scribe.h) are fixed. New functions can be added. Check `pico_scribe_abi_version()` before using the current API. Earlier unversioned libraries must be upgraded with their headers. Transcripts may change when the model or decoder changes.

On Windows and Linux x86-64 the library detects AVX2 and FMA at runtime. Supported CPUs project eight FP32 lanes at a time. Other CPUs keep the portable four-lane kernel. The wider reduction and fused instructions can change rounding, so transcripts near a decision boundary can differ across machines.

The caller shares the existing layer buffers with up to three helpers. A single available logical CPU runs alone, two to five use one helper, and six or more use up to three. Windows uses the process affinity mask. Linux uses the caller's CPU affinity. These counts describe eligible logical CPUs, not CPU-time quotas. Workers finish before the next layer overwrites its weights and are released at the end of the call.

Android builds cover `arm64-v8a`, `armeabi-v7a` with NEON, `x86_64` and `x86`. The Android runtime checks for hardware offload at run time and falls back to CPU. Vendor acceleration remains unverified. Apple targets still need Swift compilation, linking and device tests. No speed, memory or battery results are available from physical phones.

## Build from source

Run the following from the repository root with Python 3.11 or later and Clang. On Windows use LLVM-MinGW. These are build tools only.

```sh
python setup_model.py --browser-only
python sdk/build.py dist/desktop
```

The first command verifies and installs `runtime/portable/Nano.bin`. Bundle this file separately or download and verify it in app-private storage using the SHA-256 in [release.json](../release.json). Keep it immutable during recognition. The inference function checks file length and reads, so the app must verify authenticity separately.

Use the library and header in `dist/desktop/native`. On Windows, link `pico_scribe.lib` and place `pico_scribe.dll` beside the app. Linux uses `libpico_scribe.so` and macOS uses `libpico_scribe.dylib`. To cross-compile, install Zig or the `ziglang` Python package (tested with 0.17.1). Each target gets its own output directory.

```sh
python sdk/build.py dist/desktop --target aarch64-linux-gnu --target aarch64-windows-gnu
python sdk/build.py --help
```

For direct integration, `python sdk/generate.py dist/sdk` emits C11 source and a public header. Compile the source once as C. The host requires little-endian storage and Clang vector extensions. Use `-O3 -fno-strict-aliasing -ffp-contract=off -fno-math-errno`. Fast math can produce empty transcripts and is rejected. Link Linux x86-64 with `-pthread -lm` and Android with `-ldl -lm`. Keep the compiler's baseline CPU target when distributing an x86-64 build.

## Pass audio from an app

```c
#include "pico_scribe.h"
#include <stdio.h>

int recognize(const char *model, const int16_t *pcm, size_t frames, unsigned channels) {
    char text[PICO_SCRIBE_TEXT_BYTES];
    int rc = pico_scribe_transcribe_s16(model, pcm, frames, channels, text, sizeof text);
    if (rc == PICO_SCRIBE_OK) puts(text);
    return rc;
}
```

- Send **16 kHz** audio, 480–256,000 frames per channel (30 ms to 16 s). The caller handles capture, resampling and segmentation.
- `pico_scribe_transcribe_s16` accepts signed 16-bit mono or interleaved stereo. The frame count for stereo is half the sample count. If the channels nearly cancel, the mixer uses the stronger channel.
- `pico_scribe_transcribe` accepts finite mono floats in [-1, 1]. Use a UTF-8 path on Windows and the system filesystem encoding elsewhere.
- The caller owns all buffers. Capacity is in bytes including the terminating zero. Successful silence can return an empty string. Errors clear writable output.
- Run calls serially on a worker thread. The engine reuses one workspace, reads layers from storage on each call and returns `PICO_SCRIBE_BUSY` if a second call overlaps.

## Verify

On Linux x86-64, check projection tails, decoder beam widths and repeated worker startup against the portable implementation. This test uses exactly representable synthetic inputs and needs no weights.

```sh
python sdk/generate.py dist/sdk
clang -std=c11 -O3 -fno-strict-aliasing -ffp-contract=off -fno-math-errno \
  -I dist/sdk sdk/test_tiles.c -pthread -lm -o dist/test_tiles
dist/test_tiles
```

To exercise the shared library, supply the release weights and speech fixtures.

```sh
python sdk/test.py dist/desktop/native/libpico_scribe.so --clips /path/to/flac-directory
```

Replace the library filename for your OS. The speech checks require NumPy, SoundFile, the model and three [pinned LibriSpeech files](../benchmarks/utterances.csv) named `1320-122617-0027.flac`, `260-123288-0006.flac` and `8280-266249-0017.flac`. Tests verify the file hashes and normalized transcripts, including stereo inputs with reversed polarity. Omit `--clips` for interface tests alone.

Pico Scribe contributions use [CC BY-NC 4.0](../LICENSE). Retain the [Apache 2.0 license](../licenses/Apache-2.0.txt) and [third-party notices](../runtime/NOTICES.txt) with distributions.
