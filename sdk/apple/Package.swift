// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "PicoScribe",
    platforms: [.iOS(.v15), .macOS(.v12)],
    products: [.library(name: "PicoScribe", targets: ["PicoScribe"])],
    targets: [
        .target(
            name: "CPicoScribe",
            cSettings: [
                .unsafeFlags(["-O3", "-fno-strict-aliasing", "-ffp-contract=off", "-fno-math-errno"])
            ]
        ),
        .target(name: "PicoScribe", dependencies: ["CPicoScribe"]),
        .testTarget(name: "PicoScribeTests", dependencies: ["PicoScribe"])
    ],
    cLanguageStandard: .c11
)
