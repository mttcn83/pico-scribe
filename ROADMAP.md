# Research roadmap

These are open questions. The [model card](MODEL_CARD.md) describes current support.

| Question | Next experiment | Evidence needed before release |
|---|---|---|
| Which words account for the accuracy gap to full Cohere? | Substitutions account for [3,022 of the 4,487 extra edits](OPEN_ASR.md#interpretation). Break them down by corpus, speaker and word frequency. | Compare on held-out speakers, with paired uncertainty and a separate result for each corpus. |
| Can the ranking index use less memory? | Measure the contribution of rare word pairs and compare smaller representations. | Report bytes on disk, peak working set and word errors on the same input order. |
| Can the first stable words appear earlier? | Replay speech with hesitations, restarts, long pauses and real repetitions. | Measure first stable text, revisions, endpoint delay and final WER separately. |
| How does the browser hold up on phones? | Test sustained speech and file import on physical Android and iOS devices. | Record browser versions, sustained throughput, memory pressure, battery use and failures. |
| Which other GPUs can run the native engine? | Compile for additional architectures and verify kernel output. | Require direct hardware tests, transcript agreement and memory measurements before adding a target. |

Timing gains on one laptop do not establish mobile or cross-GPU performance. A candidate that saves memory but drops words needs further work.
