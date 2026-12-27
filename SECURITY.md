# Pico Scribe security policy

**[Report a vulnerability privately on GitHub](https://github.com/mttcn83/pico-scribe/security/advisories/new)** if a problem could expose recordings, transcripts or credentials, compromise a download, or allow unauthorized access to a device. If you're unsure, use the private form. Keep sensitive details out of public issues and pull requests.

For transcription errors, performance regressions and setup problems without a security impact, [open a public issue](https://github.com/mttcn83/pico-scribe/issues). Use a synthetic example and remove personal information.

## Supported versions

**Stable** is the default for downloads, the hosted Studio and security fixes. **Latest** is a public preview. Report vulnerabilities in either channel privately and include the exact tag and file hash. Older releases remain available for rollback. Backports are not guaranteed.

Reports are welcome for the hosted and offline Studio, the local server, the CLI, the installer, model files and the experimental [native app SDK](sdk/README.md). For a source build, include the commit ID. If you found the issue on an older version, report it even if you cannot safely retest it.

## What to include

- The affected component, version, operating system and relevant browser or hardware.
- The steps needed to reproduce the problem, including any required permissions or settings. Use a short synthetic clip if audio matters.
- What you expected, what happened and who could be affected. For a download mismatch, include the asset name and observed SHA-256.

Test only on systems you own or have permission to test. Avoid disrupting services or accessing anyone else's data. If you encounter private data, stop and describe the exposure without copying the data. Remove credentials, personal paths, real recordings and private transcripts from logs and screenshots before sharing them, even in a private report.

## Coordinating disclosure

Use the private advisory thread for follow-up questions, reproduction details and proposed fixes. Please coordinate public disclosure there so affected users have a chance to update. Check [published advisories](https://github.com/mttcn83/pico-scribe/security/advisories) for affected versions and mitigation guidance.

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
