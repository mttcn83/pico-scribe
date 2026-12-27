# Privacy and security

## What leaves the device

The hosted site requests static files from GitHub Pages. Pressing **Load model** downloads about 312 MB on first use. The provider receives ordinary request metadata such as IP address and user agent. The page serves its fonts and scripts locally and includes no analytics. Transcription runs in a WebAssembly worker. Importing a recording does not send it to a transcription service.

The offline ZIP uses a local model file. Its page disallows network connections via Content Security Policy. The native Studio runs a local HTTP server on the loopback interface and sends audio from the browser to that process. Keep it bound to loopback and stop it after use. Other programs on the same machine are outside the browser security boundary.

The browser may cache the model and retain reading and microphone preferences. Clearing site data removes that cache and those preferences. Exported audio and text remain wherever you save them. The native CLI writes plain-text transcripts beside input files. Keep private recordings, transcripts, training manifests and benchmark scratch directories outside the source tree.

## Verifying a download

Use the [tagged release](https://github.com/mttcn83/pico-scribe/releases) that matches your source checkout. Compare the results below with [SHA256SUMS](SHA256SUMS). The third hash covers the model extracted from the ZIP. Only the native engine uses the separate ranking file.

```powershell
Get-FileHash .\Pico-Scribe.zip -Algorithm SHA256
Get-FileHash .\ranker.bin -Algorithm SHA256
Get-FileHash .\Nano.bin -Algorithm SHA256
```

The installer checks both byte length and SHA-256 before moving a file into place. The hosted loader checks each part of the model. Checksums detect corruption or a mismatched version. They cannot authenticate a compromised source or release account.

## v1.0.0 publication review

The release review covered the public Git tree and its history, the release files and unpacked ZIP, and the generated Pages files. It included these checks.

- Reviewed file paths, text, strings in binary payloads, archive entries, preview image metadata, commit identity, repository links and checksums. Checked for credential patterns, personal paths, machine-specific configuration, private messages, logs and recording files.
- Checked the model, ranking index and browser payload against the release manifest. Compared the packaged notices with the source and checked attribution and font licenses.
- Exercised browser opt-in download, rejection of damaged model data, retry, cache reuse and local file transcription. Inspected network requests during file transcription.
- Reviewed local server binding, request origin checks, allowed paths, audio validation and request limits.

This is a project-maintainer review. It does not certify the absence of vulnerabilities or establish the safety of arbitrary inputs, third-party packages or modified builds.

## Reports

Use [private vulnerability reporting](https://github.com/mttcn83/pico-scribe/security/advisories/new) for security issues. Include the release tag, platform and a minimal reproduction with synthetic data. Keep credentials, recordings and personal logs out of public issues.
