# Embed Pico Scribe in an Android app

The Java binding targets Android 5.0 (API 21) and later. It processes one 16 kHz utterance at a time on a worker thread. Recording, voice detection, resampling and file storage belong to the app.

## Build and package

Run these commands from the repository root with Python 3.11+ and the Android NDK. The reference build used NDK r27d.

```sh
python sdk/generate.py dist/sdk --android-ndk "$ANDROID_NDK_HOME"
python sdk/android/check.py dist/sdk --android-ndk "$ANDROID_NDK_HOME"
python setup_model.py --browser-only
```

1. Copy `dist/sdk/java/dev/picoscribe/PicoScribe.java` to `app/src/main/java/dev/picoscribe/`.
2. Copy the generated `jniLibs` directory to `app/src/main/jniLibs`. It contains `libpico_scribe.so` for `arm64-v8a`, `armeabi-v7a` with NEON, `x86_64` and `x86`. Use Android App Bundle ABI splits or include only ABIs the app ships. Preserve the Java package and JNI names. With R8 add `-keep class dev.picoscribe.PicoScribe { *; }`.
3. Install one verified `runtime/portable/Nano.bin` in app-private storage. Check its length and SHA-256 against the pinned [manifest](../release.json) before use. Keep the file unchanged throughout recognition. The same weights work on all four ABIs. Avoid loading the entire model into a Java array.

## Transcribe a recording

```kotlin
import dev.picoscribe.PicoScribe
import java.io.File

// Run on a serial background executor. Pass only the samples actually recorded.
fun transcribe(filesDir: File, pcm: ShortArray, channels: Int): String {
    check(PicoScribe.abiVersion() == 1)
    return PicoScribe.transcribe(File(filesDir, "Nano.bin"), pcm, channels)
}
```

Pass 480–256,000 frames (30 ms to 16 seconds). Use signed 16-bit mono or interleaved stereo with `channels` set to 1 or 2. A stereo frame contains two samples. For normalized mono floats in [−1, 1], use `PicoScribe.transcribe(model, floatArray)`. Split longer recordings at pauses. Invalid lengths and channel counts throw `IllegalArgumentException`. An unreadable model, concurrent call or decoder error throws `IllegalStateException`.

## Execution and verification

API 21–28 uses CPU SIMD. On API 29+ the native library [loads NNAPI at runtime](https://developer.android.com/ndk/guides/using-newer-apis) and tries supported accelerator and GPU devices for the feed-forward projections. Missing symbols, unsupported operations, execution failures or failed numerical checks leave those projections on CPU. The rest of the model runs on CPU. Custom Android C builds link with `-ldl -lm`.

After a successful call, `PicoScribe.lastOffload()` reports a process-wide bit mask. Zero means CPU only. The `ACCELERATOR` bit can represent an NPU or DSP, and `GPU` identifies GPU use. The bit mask records completed work, not speed or battery savings.

The build check inspects machine type, JNI and C exports, 16 KiB ELF segment alignment and dependencies for each ABI. Verify APK packaging separately. With earlier weights, an Android 14 x86_64 emulator passed [Smoke.java](android/Smoke.java) on CPU with all three [SDK fixtures](test.py), including normalized mono floats and signed 16-bit mono and stereo. Speech checks on this preview are pending on all Android targets, including hardware acceleration. Check available memory, thermal behavior, speed and transcript accuracy on target phones.

To repeat the smoke test, compile `Smoke.java` alongside the generated binding in a test build. Call `Smoke.main` off the main thread with the local model path followed by one or more pairs of raw mono little-endian float32 file paths and corresponding `reference_sha256` values from [utterances.csv](../benchmarks/utterances.csv). Decode the pinned FLAC fixtures to 16 kHz float32 without adding a WAV header. Keep the test class and fixtures out of release builds.
