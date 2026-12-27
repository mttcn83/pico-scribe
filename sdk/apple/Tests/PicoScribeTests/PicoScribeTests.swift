import Foundation
import PicoScribe
import XCTest

final class PicoScribeTests: XCTestCase {
    func testLimits() {
        XCTAssertEqual(PicoScribe.abiVersion, 1)
        XCTAssertEqual(PicoScribe.sampleRate, 16_000)
        XCTAssertEqual(PicoScribe.sampleCount, 480...256_000)
    }

    func testRejectsPartialStereoFrame() async throws {
        do {
            _ = try await PicoScribe.transcribe(
                model: URL(fileURLWithPath: "/missing.bin"),
                pcm16: Array(repeating: 0, count: 961),
                channels: 2
            )
            XCTFail("A stereo utterance must have complete frames")
        } catch let error as PicoScribeError {
            XCTAssertEqual(error, .invalidAudio)
        }
    }

    func testRejectedInputs() async throws {
        let missing = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        for count in [479, 480, 256_001] {
            do {
                _ = try await PicoScribe.transcribe(model: missing, samples: Array(repeating: 0, count: count))
                XCTFail("Expected rejection")
            } catch let error as PicoScribeError {
                XCTAssertEqual(error, count == 480 ? .invalidModel : .invalidAudio)
            }
        }
    }

    func testSilence() async throws {
        guard let path = ProcessInfo.processInfo.environment["PICO_SCRIBE_MODEL_PATH"] else {
            throw XCTSkip("Set PICO_SCRIBE_MODEL_PATH to the verified Nano.bin")
        }
        let text = try await PicoScribe.transcribe(
            model: URL(fileURLWithPath: path), samples: Array(repeating: 0, count: 16_000)
        )
        XCTAssertEqual(text, "")
        let stereo = try await PicoScribe.transcribe(
            model: URL(fileURLWithPath: path),
            pcm16: Array(repeating: 0, count: 32_000),
            channels: 2
        )
        XCTAssertEqual(stereo, "")
    }
}
