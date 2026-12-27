# English recognition accuracy

Mean word error rate was **5.203%** for Latest and **5.221%** for Stable. Across 1,548,677 reference words, Latest made 135 fewer word errors. The two versions use different weights and native runtimes. These results measure the complete systems.

**v1.1.0-preview.1 remains a preview.** Errors increased on AMI (+33), GigaSpeech (+46), VoxPopuli (+1). A single additional edit on any split blocks stable promotion.

| Dataset | Files | Stable v1.0.1 | Latest v1.1.0-preview.1 | Change in errors | Cohere Nano | Full Cohere 2.0 |
|:--|--:|--:|--:|--:|--:|--:|
| AMI | 7,715 | 7.895% | 7.935% | +33 | 7.888% | 6.543% |
| Earnings22 | 341 | 5.170% | 5.157% | -2 | 5.144% | 4.313% |
| GigaSpeech | 18,757 | 7.279% | 7.291% | +46 | 7.328% | 7.113% |
| SPGISpeech | 39,341 | 3.185% | 3.167% | -174 | 3.157% | 2.965% |
| URGENT 2024 | 1,000 | 8.514% | 8.396% | -22 | 8.870% | 6.773% |
| Monsoon English (India) | 2,102 | 2.885% | 2.850% | -17 | 2.871% | 2.742% |
| VoxPopuli | 628 | 1.620% | 1.625% | +1 | 1.614% | 1.316% |
| **Mean** | **69,884** | **5.221%** | **5.203%** | | **5.268%** | **4.538%** |

## Interpretation

The mean gives each split equal weight. In the table below, pooled WER gives every reference word equal weight. Lower WER is better. One edit is a substitution, deletion or insertion.

| System | Substitutions | Deletions | Insertions | Total errors | Pooled WER |
|:--|--:|--:|--:|--:|--:|
| Stable | 32,817 | 9,943 | 27,577 | 70,337 | 4.542% |
| Latest | 32,805 | 9,984 | 27,413 | 70,202 | 4.533% |
| Cohere Nano | 32,661 | 9,893 | 27,755 | 70,309 | 4.540% |
| Full Cohere 2.0 | 29,795 | 9,294 | 26,761 | 65,850 | 4.252% |

The confidence intervals below use 2,000 paired bootstrap draws within each split. The unit is one recording, or one full call on Earnings22. Each draw gives the seven splits equal weight. Negative changes favor the preview. Intervals spanning zero leave the direction uncertain. Shared speakers and repeated evaluations can affect these estimates.

| Comparison | Mean change in WER, percentage points | 95% interval |
|:--|--:|--:|
| Latest minus Stable | -0.018 | -0.049 to +0.008 |
| Latest minus Cohere Nano | -0.065 | -0.142 to +0.003 |
| Latest minus Full Cohere 2.0 | +0.665 | +0.578 to +0.763 |

## Procedure

We ran the [preview weights](release.json) through the native CUDA engine on all 69,884 files. We verified the saved stable and reference predictions on the same inputs and checked IDs, reference lengths and edit counts. We rescored both Pico Scribe versions with the [pinned English scorer](https://github.com/huggingface/open_asr_leaderboard/blob/8a1fd3247ede149d1bfa38a9b03b1e5293c9d34f/normalizer/eval_utils.py) using normalization and compound merging. Earnings22 contains 341 chunks reassembled into six calls before scoring.

These are local regression tests on previously inspected datasets. A 917-record diagnostic subset included all the Earnings22 segments. Treat small gains cautiously. The browser uses a different decoder. No leaderboard submission was made.

[Latest counts](benchmarks/preview/accuracy.json) · [Stable counts](benchmarks/accuracy.json) · [Paired measurements](benchmarks/preview/checks.json) · [Timing](BENCHMARKS.md)
