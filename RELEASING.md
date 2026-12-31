# Publishing a checkpoint

**Stable** is the default for installations, the hosted Studio and GitHub's standard download link. [**Latest**](https://github.com/mttcn83/pico-scribe/tree/latest) is the public preview branch. Its numbered prereleases are opt-in. Preserve all prior tags and assets. Keep weights, ranking index and source from the same tag.

## Preview checks

Review all seven splits against the pinned stable baseline. Run `python verify_preview.py --assets` on the preview checkout with the release ZIP in `runtime/` and the matching model installed. This checks provenance and records any regressions in the evidence. The separate `python verify_preview.py --promotion` check must reject **any** increase in edits on an individual split, even if the average improves or the rounded WER is unchanged.

Publish a preview only after testing, with its losses listed and GitHub's prerelease flag set. Leave the stable branch, default downloads, Pages deployment and model files at the Hub root unchanged. Update the two channel links and checksums only after verifying public downloads. Stable promotion requires a separate release, new evaluation, passing stable checks and review.

## Before tagging a stable release

1. Create a fresh checkout and keep the preceding release as a separate worktree. Update the version in the installer, packager, notices, Studio, model card and site. Record the changes and limitations in [CHANGELOG.md](CHANGELOG.md).
2. Place the tested weights and ranker in the paths documented in the [model card](MODEL_CARD.md). Rebuild the HTML with `python runtime/portable/source/build.py` and `python runtime/build_studio.py`. Run `python runtime/bundle.py --update-release`. Generate `SHA256SUMS` from the new manifest in its existing file order.
3. Run the [benchmark protocol](benchmarks/README.md) on the reference machine. Compare with the previous release, including both seven-split reports. Review every difference, including timing variation and reference-engine drift. Keep measurements from failed runs for diagnosis. A changed protocol needs a new matched baseline.
4. Update the public aggregate reports and tables. Record the evidence with `python verify_release.py --record --previous ../previous/benchmarks`. The verifier rejects regressions in the submitted reports. CI verifies the recorded fingerprints on each push and pull request. CPU CI does not remeasure CUDA performance or download the speech corpus.
5. Run `python verify_release.py --assets`. Install the release in a clean checkout with `python setup_model.py --from-dir ../candidate/runtime`, then test the CLI, Python API, offline ZIP and generated site. Review all tracked files, archive contents, metadata and outgoing Git history as described in [SECURITY.md](SECURITY.md).

### Studio v1.0.1 evidence

This patch adds speed and memory displays to Studio and keeps the v1.0.0 model. Leave the v1.0.0 reports in place with their original version. Review fresh checks separately. Use a clean, complete copy of the v1.0.0 source at `../previous` when recording the new release evidence.

```sh
python verify_release.py --record --previous ../previous/benchmarks
python verify_release.py --assets
```

The verifier checks the original release evidence, model and ranking index hashes, inference code, benchmark inputs and unchanged report bytes. It records a fresh fingerprint of the complete release inputs, including the Studio code and new manifest. Only v1.0.1 can use this specific v1.0.0 evidence. Future releases must provide matching new measurements and pass the regression checks above.

## Stable release and Pages

After CI passes, create a new annotated or lightweight tag on the reviewed commit. In PowerShell, with GitHub CLI authenticated in the project checkout, use the tag recorded in the manifest.

```powershell
$tag = (Get-Content release.json -Raw | ConvertFrom-Json).version
git tag $tag
git push origin "refs/tags/$tag"
gh release create $tag --draft --verify-tag --title "Pico Scribe $tag" --notes-file CHANGELOG.md runtime/Pico-Scribe.zip runtime/ranker.bin release.json SHA256SUMS
```

Check the draft asset sizes and SHA-256 digests against the reviewed manifest. Verify the notes apply to the selected version. Then publish and deploy that exact tag.

```powershell
gh release edit $tag --draft=false --latest
gh workflow run pages.yml --ref main -f "checkpoint=$tag"
```

The Pages workflow checks out the selected tag, checks the version, verifies the pinned archive and model and builds the Studio. Check the [deployment](https://github.com/mttcn83/pico-scribe/actions/workflows/pages.yml), anonymous download and a real local transcription. A source push alone does not replace a deployed checkpoint.

For a homepage layout fix between releases, add `-f homepage=true` to the dispatch command. This takes only `site/index.html` and `site/home.css` from the selected workflow revision. The release manifest and other site assets must match the tag. Omit the option to restore the tagged homepage.

## Restoring an earlier version

Select a verified previous release, make it latest with `gh release edit <tag> --latest`, then dispatch `pages.yml` with that same checkpoint. Check the site and download again. Leave existing tags in place. For a local rollback use a [separate worktree](CHANGELOG.md#rollback).

## Desktop packages

Desktop has its own tags, beginning with `desktop-v1.0.0`. It uses the v1.0.1 release files and keeps the stable model download and channel manifest unchanged. Build the Linux archive on a clean x86-64 Linux checkout with GCC and Python 3.12.

```sh
python setup_model.py
python -m pico_scribe.build
python -m unittest pico_scribe.test_desktop
python -m pico_scribe.package
```

Before packaging, put the verified stable `Pico-Scribe.zip` in `runtime/` alongside `ranker.bin`. The package command checks these assets, the installed weights and the original release evidence. Test the extracted launcher on CPU and CUDA, the CLI on pinned audio, and Studio on loopback. Check the archive for unexpected files, private paths and credentials. Publish the tarball and matching checksum from `dist/` as a separate GitHub release with `--latest=false`. Verify that the standard latest download still points to the stable model tag.
