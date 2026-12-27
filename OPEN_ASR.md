# English recognition accuracy

**Pico Scribe v1.0.0 averaged 5.221% word error rate** across seven public English splits. Full Cohere scored better on every split. The small difference from stock Nano is inconclusive. The main advantage of Pico Scribe is [speed and memory use](BENCHMARKS.md).

These local measurements use the native engine. The browser uses a different decoder. There was no leaderboard submission.

| Dataset | Inputs | Pico Scribe | Cohere Nano | Full Cohere 2.0 |
|:--|--:|--:|--:|--:|
| AMI | 7,715 | 7.895% | 7.888% | 6.543% |
| Earnings22 | 341 | 5.170% | 5.144% | 4.313% |
| GigaSpeech | 18,757 | 7.279% | 7.328% | 7.113% |
| SPGISpeech | 39,341 | 3.185% | 3.157% | 2.965% |
| URGENT 2024 | 1,000 | 8.514% | 8.870% | 6.773% |
| Monsoon English (India) | 2,102 | 2.885% | 2.871% | 2.742% |
| VoxPopuli | 628 | 1.620% | 1.614% | 1.316% |
| **Mean** | **69,884** | **5.221%** | **5.268%** | **4.538%** |

## Interpretation

Each split contributes equally to the mean. Pico Scribe led stock Nano on GigaSpeech and URGENT 2024. Nano led on the other five.

Counting all 1,548,677 reference words equally changes the ordering. Summing the [per-split counts](benchmarks/accuracy.json) gives 178 fewer insertions for Pico Scribe than for stock Nano, offset by 156 more substitutions and 50 more deletions.

| Engine | Substitutions | Deletions | Insertions | Total edits |
|---|---:|---:|---:|---:|
| Pico Scribe | 32,817 | 9,943 | 27,577 | 70,337 |
| Cohere Nano | 32,661 | 9,893 | 27,755 | 70,309 |
| Full Cohere 2.0 | 29,795 | 9,294 | 26,761 | 65,850 |

The average change relative to Nano was −0.046 percentage points. A paired 95% bootstrap interval from 2,000 draws ran from −0.122 to +0.024 points. The change from full Cohere was +0.683 points, with an interval from +0.590 to +0.783. Resampling used scored recordings within each split, including whole calls for Earnings22. The intervals do not account for shared speakers or repeated experiments.

## Procedure

We decoded all inputs with the 312,306,176-byte model identified in [release.json](release.json). We checked IDs and durations against saved predictions from both reference models and recomputed word errors with the pinned [Open ASR English scorer](https://github.com/huggingface/open_asr_leaderboard/blob/8a1fd3247ede149d1bfa38a9b03b1e5293c9d34f/normalizer/eval_utils.py). English normalization and compound merging were enabled. Earnings22 chunks were rejoined in sequence into six calls before scoring.

These are regression measurements on previously evaluated data. A 917-row diagnostic subset included every Earnings22 segment. Removing those rows left 68,967 inputs across six splits. Those means were 5.262% for Pico Scribe, 5.317% for stock Nano and 4.607% for full Cohere. No test audio or transcripts entered training.

[Detailed error counts](benchmarks/accuracy.json) · [Pinned configuration](https://github.com/huggingface/open_asr_leaderboard/blob/8a1fd3247ede149d1bfa38a9b03b1e5293c9d34f/scripts/submit_utils.sh)
