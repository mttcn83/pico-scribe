# Pico Scribe for iOS and macOS

This local Swift package wraps the [versioned C ABI](../README.md#platforms) for iOS 15+ and macOS 12+ with Swift 5.9. It uses the portable CPU engine and a local copy of `Nano.bin`. No Python, browser, CUDA or network access is required while transcribing. The C archives passed cross-compilation checks. [Swift and device validation](#validation-status) are pending.

## Set up

From the checkout root, generate the C files and install the [verified weights](../README.md#build-from-source) on the development machine.

```sh
python3 sdk/generate.py sdk/apple/Sources/CPicoScribe
python3 setup_model.py --browser-only
PICO_SCRIBE_MODEL_PATH="$PWD/runtime/portable/Nano.bin" swift test --package-path sdk/apple -c release
```

Regenerate the C files after updating the SDK or portable runtime. Add `sdk/apple` as a **local package** in Xcode and link the `PicoScribe` product to the app. The package sets C compiler flags for floating-point and aliasing behavior. SwiftPM restricts remote dependencies with these flags. Keep fast math disabled.

Bundle the verified `runtime/portable/Nano.bin` as a target resource or install it in private app storage. For downloaded files verify the SHA-256 against the pinned [release manifest](../../release.json) before use. Keep the file unchanged while recognition is running. Include the [notices](../../runtime/NOTICES.txt) and applicable [license terms](../../LICENSE) when distributing the app.

## Use from Swift

```swift
import Foundation
import PicoScribe

func transcript(for samples: [Float]) async throws -> String {
    guard let model = Bundle.main.url(forResource: "Nano", withExtension: "bin") else {
        throw PicoScribeError.invalidModel
    }
    return try await PicoScribe.transcribe(model: model, samples: samples)
}
```

Pass mono floats in `[-1, 1]` at 16 kHz. For interleaved signed 16-bit PCM at the same rate, use `try await PicoScribe.transcribe(model: model, pcm16: samples, channels: 2)`. Set `channels` to 1 for mono. Each channel must contain 480 to 256,000 samples. Decode container formats and resample audio before calling the API.

The wrapper serializes work off the main thread because the C runtime shares buffers. Await each utterance before submitting the next. Cancelling a task discards its result but cannot abort queued or active native work. The app owns microphone permissions, capture and segmentation.

## Validation status

Cross-compilation produced static C archives for arm64 iOS, arm64 and x86_64 iOS Simulator, and arm64 and x86_64 macOS. Each archive exported all four ABI v1 functions. This checked target code generation with Zig's Darwin headers on Windows. Xcode linking, Swift tests, on-device transcription, peak memory and throughput still need Apple hardware. The Swift tests cover ABI and sample limits, missing weights, incomplete stereo frames and optional silence with verified weights.
