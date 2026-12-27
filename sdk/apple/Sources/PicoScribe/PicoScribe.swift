import CPicoScribe
import Dispatch
import Foundation

public enum PicoScribeError: Error, Equatable {
    case invalidAudio
    case invalidModel
    case bufferTooSmall
    case busy
    case invalidText
    case native(Int32)
}

public enum PicoScribe {
    public static let abiVersion = Int(pico_scribe_abi_version())
    public static let sampleRate = Int(PICO_SCRIBE_RATE)
    public static let sampleCount = Int(PICO_SCRIBE_MIN_SAMPLES)...Int(PICO_SCRIBE_MAX_SAMPLES)

    // The portable C engine shares its work buffers across the process.
    private static let worker = DispatchQueue(label: "PicoScribe.inference", qos: .userInitiated)

    private enum Input: Sendable {
        case mono([Float])
        case signed16([Int16], Int)
    }

    /// Pass verified local weights and a mono, 16 kHz utterance in [-1, 1].
    /// Cancellation discards the result. It cannot interrupt the native call.
    public static func transcribe(model: URL, samples: [Float]) async throws -> String {
        guard sampleCount.contains(samples.count) else { throw PicoScribeError.invalidAudio }
        return try await submit(model, .mono(samples))
    }

    /// Pass interleaved signed 16-bit mono or stereo PCM at 16 kHz.
    public static func transcribe(model: URL, pcm16: [Int16], channels: Int) async throws -> String {
        guard (channels == 1 || channels == 2), pcm16.count % channels == 0,
              sampleCount.contains(pcm16.count / channels) else {
            throw PicoScribeError.invalidAudio
        }
        return try await submit(model, .signed16(pcm16, channels))
    }

    private static func submit(_ model: URL, _ input: Input) async throws -> String {
        try Task.checkCancellation()
        guard model.isFileURL, !model.path.contains("\0") else {
            throw PicoScribeError.invalidModel
        }
        let text: String = try await withCheckedThrowingContinuation { continuation in
            worker.async {
                continuation.resume(with: Result { try recognize(model, input) })
            }
        }
        try Task.checkCancellation()
        return text
    }

    private static func recognize(_ url: URL, _ input: Input) throws -> String {
        var bytes = [CChar](repeating: 0, count: Int(PICO_SCRIBE_TEXT_BYTES))
        let status: Int32 = url.withUnsafeFileSystemRepresentation { path in
            bytes.withUnsafeMutableBufferPointer { output in
                switch input {
                case .mono(let pcm):
                    return pcm.withUnsafeBufferPointer { audio in
                        pico_scribe_transcribe(
                            path, audio.baseAddress, audio.count, output.baseAddress, output.count
                        )
                    }
                case .signed16(let pcm, let channels):
                    return pcm.withUnsafeBufferPointer { audio in
                        pico_scribe_transcribe_s16(
                            path, audio.baseAddress, audio.count / channels, UInt32(channels),
                            output.baseAddress, output.count
                        )
                    }
                }
            }
        }
        switch status {
        case Int32(PICO_SCRIBE_OK):
            guard let text = bytes.withUnsafeBufferPointer({ ptr in
                ptr.baseAddress.flatMap { String(validatingUTF8: $0) }
            }) else { throw PicoScribeError.invalidText }
            return text
        case Int32(PICO_SCRIBE_INVALID): throw PicoScribeError.invalidAudio
        case Int32(PICO_SCRIBE_MODEL): throw PicoScribeError.invalidModel
        case Int32(PICO_SCRIBE_BUFFER): throw PicoScribeError.bufferTooSmall
        case Int32(PICO_SCRIBE_BUSY): throw PicoScribeError.busy
        case Int32(PICO_SCRIBE_ENCODING): throw PicoScribeError.invalidText
        default: throw PicoScribeError.native(status)
        }
    }
}
