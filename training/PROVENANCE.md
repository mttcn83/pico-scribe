# Training history and reproducibility

Pico Scribe is an independent adaptation of [Cohere Labs' Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) at revision `d99838e261282b5198596c33d7a106ca66230ff0`. The model card lists [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). Pico Scribe uses mixed-precision quantization, custom packing and a local ranker. See the release notices for model, tokenizer and runtime credits.

## Encoder fine-tune

The preview starts from v1.0.1 and trains 632,064 encoder parameters in 457 tensors. The bridge, decoder and quantized projection matrices remain frozen. Training ran for 180 updates with a learning rate of 0.000003 and seed 67181. There were 1,834 training presentations, counting repeats and constructed pairs. Of these, 750 came from LibriSpeech, 447 from VoxPopuli, 369 from FLEURS, 62 from AMI and 206 from paired examples.

The frozen starting model supplies the target distribution. A clean teacher can shift probability toward a reference word when it gives the word more support. End tokens and joined-speaker examples retain the original targets. See [training sources and teacher revision](../runtime/NOTICES.txt).

After BF16 rounding, 267,871 values across 397 tensors differ from the starting weights. The updates are stored directly in the pack. There is no teacher or additional adapter at inference. The [recorded training settings](../benchmarks/preview/checks.json) describe this run. The public LoRA tools below train separate adapters and cannot reproduce this fine-tune bit for bit.

## Starting model

**Pico Scribe v1.0.0** uses the quantized Nano transcription weights without LoRA updates. Removing the zeroed adapter storage saved 7,077,888 bytes. The resulting `Nano.bin` is 312,306,176 bytes with SHA-256 `e04e5a620a9a0221a4cc705612fee4c48c8a457712b6fafc17f7c75d85d5abd9`. The [training CLI](README.md) starts a new external adapter or loads a matching local research checkpoint.

## Earlier embedded-adapter experiments

The following development history describes past experiments. None of these adapters are present in v1.0.0.

An earlier research build used conversation step 640 (`talkone/s0640`) on the 5/4/5 backbone. At that step the run had presented 6,157 clips totaling 15.191 hours, including 2,336 LibriSpeech, 1,131 VoxPopuli, 1,088 FLEURS and 1,602 AMI presentations. That historical adapter had SHA-256 `72f1c2d6848c705f71becccf2cbb907dcb31129c63911b50bac471fe7e587ac1`.

## Follow-up experiment

We tested a 560-step continuation on the same backbone. We rejected the candidate after it increased errors on both larger evaluation panels. The optional training recipe is included for research.

The aim was to preserve more of what speakers actually say at the start of a phrase. LibriSpeech train-other-500 excerpts were cut between words using [Loren Lugosch's 2019 alignments](https://doi.org/10.5281/zenodo.2619474), distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We filtered boundaries, varied the leading margin and used the corresponding LibriSpeech-PC text. The eligible pool contained 3,638 excerpts from 54 speakers. A further 1,037 excerpts from 19 different speakers were reserved for development. The run used 1,892 distinct interior excerpts. The alignment checks included a listening sample, so individual word boundaries can still contain mistakes.

The run presented 5,459 clips totaling 11.405 hours, including 2,537 aligned excerpts, 1,501 full LibriSpeech examples, 609 AMI examples, 443 VoxPopuli examples and 369 FLEURS examples. These counts include repeated examples. Seed 8911, peak learning rate 0.000012, augmentation probability 0.25 and a frozen clean-speech teacher were used. In aligned excerpts, the first two supervised tokens other than the end marker receive five times the weight and a 90% label target. Other tokens receive 92% clean teacher and 8% label supervision. See [the continuation recipe](README.md) for the loss and input format. The timing annotations and audio are excluded from the distribution.

## Historical runs

The starting punctuation-aware checkpoint, `pc1467`, came from a separate BF16 run with LibriSpeech audio and LibriSpeech-PC text. It used rank 16, alpha 32, batches of up to ten, AdamW, 60 steps of warmup, gradient clipping at 1 and a peak learning rate of 0.000075 reduced by source shard. Its selected step covered 14,638 clips from 136 speakers, about 49.5 hours. The original 18,682-clip run continued beyond that step. Selection used development data. An earlier, separate exploratory pilot inspected 600 test-other clips. This limits claims of fully blind development.

Two subsequent experiments trained directly against a frozen reconstruction of the deployed weights.

| Setting | Mixed speech (`mixone`) | Conversation (`talkone`) |
|---|---:|---:|
| Initial adapter | pc1467 | mixone step 960 |
| Encoder bits, layers 0–1 / 2–19 / 20–23 | 6 / 5 / 6 | 5 / 4 / 5 |
| Decoder large matrices | 8 bits | 8 bits |
| Random seed | 5251 | 6594 |
| Peak learning rate | 0.000030 | 0.000022 |
| Augmentation probability | 0.50 | 0.56 |
| Clean teacher loss weight | 0.30 | 0.32 |
| Target auxiliary share including dialogue | 0.52 | 0.62 |
| Target dialogue share overall | 0 | 0.24 |
| Steps and checkpoint interval | 960 / 320 | 960 / 320 |
| Maximum batch and seconds budget | 10 / 140 | 10 / 140 |
| Training presentations | 9,107 | 9,241 |
| Audio hours presented | 27.729 | 22.975 |

The mixed-speech population had 6,119 LibriSpeech, 2,710 VoxPopuli and 2,538 FLEURS clips. The final log recorded 4,431, 2,409 and 2,267 presentations respectively. For conversation, the population had 8,211 LibriSpeech clips, the same two auxiliary pools and 3,315 AMI clips drawn from the 5,422-clip training pool. Presentations totaled 3,466 LibriSpeech, 1,797 VoxPopuli, 1,713 FLEURS and 2,265 AMI. Presentations count draws, which can include repeats. Audio hours sum pre-augmentation durations.

### Applying these settings

The mixed-speech schedule is the CLI default. These examples use your own manifests and start a fresh adapter on v1.0.0.

```sh
python -m training train --data data/mixed.jsonl --output runs/mixed
python -m training train --data data/conversation.jsonl --output runs/conversation --random-seed 6594 --aux-fraction 0.62 --dialog-fraction 0.24 --augmentation 0.56 --teacher 0.32 --lr 0.000022
```

The second command expects a manifest with all three pools. To preserve the historical schedule through the selected checkpoint, keep `--steps 960` and use `s0640`. Setting `--steps 640` changes the cosine decay from the first update. To continue from a compact training run, pass its checkpoint directory with `--seed`. The CLI preserves the frozen model's precision. It cannot turn a 6/5/6 backbone into the historical 5/4/5 one.

## What the code does

1. **Load.** The original continuation trainer loaded the BF16 checkpoint and replaced 325 large matrices with their dequantized deployment values. [The public loader](backbone.py) reconstructs all 880 unique frozen transcription tensors directly from `Nano.bin`. Encoder scales are FP16 per 64 weights at six bits and per 32 weights at four or five bits. Decoder scales are FP32 per row. The token and output embeddings share storage. The timestamp alignment head is unused and absent from the pack.
2. **Adapt.** All four decoder layers and encoder layers 16–23 have rank-16, alpha-32 LoRA on query, key, value and output attention projections. Decoder cross-attention is included. Only the 128 FP32 student matrices receive gradients. Evaluation mode freezes dropout and batch-normalization statistics. The teacher is a fixed copy of the starting adapter sharing the same frozen backbone.
3. **Sample.** [The sampler](data.py) preserves manifest order within each pool before seeded shuffling. If dialogue exists, shuffle it once with seed + 19. For auxiliary size A, combined secondary fraction F and overall dialogue fraction D, add round(A × D / (F − D)) dialogue draws to the auxiliary pool. Each epoch shuffles the main and combined pools, repeating rows to reach the target proportions. Duration sorting uses a random factor in [0.97, 1.03]. A batch closes at the clip cap or when adding the next clip would make the new count times that clip's duration exceed the seconds budget. Completed batches are shuffled.
4. **Augment.** The per-step RNG uses seed + 2389 × step. Selected examples can receive slight tempo variation, short delayed reflections, filtering, white or colored noise at 7–27 dB SNR and extra leading or trailing silence. Random gain and clipping finish the transform. The clean branch receives the unmodified audio.
5. **Optimize.** [The training loop](fit.py) uses the tokenizer's English verbatim transcription prompt and masks prompt positions. It mixes target token cross-entropy with cross-entropy against the teacher's clean posterior. AdamW uses weight decay 0.01 and global gradient-norm clipping at 1. For a 960-step run, the learning rate warms up for 64 steps and follows a cosine multiplier from 1 to 0.25. Each checkpoint stores only the student.
6. **Save.** Compact training writes a separate checkpoint bound to the base metadata. The [legacy exporter](export.py) supports older packs with embedded adapter ranges only. The ranker, voice detector, base matrices and runtime kernels stay unchanged.

## Data sources and attribution

The training sources here contain no corpus audio, per-clip labels, user recordings, access credentials or evaluation references.

- **LibriSpeech and LibriSpeech-PC.** [Panayotov, Chen, Povey and Khudanpur](https://www.openslr.org/12/) supplied read English speech. [Meister, Novikov, Karpov, Bakhturina, Lavrukhin and Ginsburg](https://www.openslr.org/145/) supplied punctuated transcripts. Both sources list [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Training audio from the [OpenSLR mirror](https://huggingface.co/datasets/openslr/librispeech_asr) was joined to train-clean-100 and train-other-500 labels by utterance ID. Continuation kept nonempty labels and 1–21 second clips. Main-pool shards differed between the runs.
- **VoxPopuli English.** Wang et al., [dataset](https://huggingface.co/datasets/facebook/voxpopuli) and [project](https://github.com/facebookresearch/voxpopuli). The dataset lists [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Original proceedings come from the [European Parliament](https://multimedia.europarl.europa.eu/en/home), which publishes a [source-material notice](https://www.europarl.europa.eu/legal-notice/en/). The first [pinned English training shard](https://huggingface.co/datasets/facebook/voxpopuli/tree/42f01879c780b4a2e90ec0b4f616c2ece526e4f1/en) supplied human-labeled clips. Speaker and split IDs were cross-checked against official annotations. Identified validation and test speakers were excluded.
- **FLEURS en-US.** Conneau et al., Google, [FLEURS](https://huggingface.co/datasets/google/fleurs), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [pinned training archive and TSV](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/en_us) supplied English readings. These labels lack speaker identifiers, so cross-corpus speaker overlap cannot be ruled out.
- **AMI.** The [AMI Consortium](https://groups.inf.ed.ac.uk/ami/corpus/) publishes the meeting corpus and annotations under [CC BY 4.0](https://groups.inf.ed.ac.uk/ami/corpus/license.shtml). [Edinburgh CSTR's individual-headset training split](https://huggingface.co/datasets/edinburghcstr/ami/tree/46f28f2503e2ec48f8867a84eef356c70476beab/ihm) was matched to the [manual annotations](https://groups.inf.ed.ac.uk/ami/download/) from release 1.6.2. Complete words, punctuation, fillers and repetitions were retained. Filters rejected incomplete words, nonverbal events and substantial speaker overlap. The 5,422 eligible recordings span 107 speakers in 76 meetings.

The two auxiliary sources were decoded to mono 16 kHz float32. Labels retained case and punctuation with whitespace collapsed. Filters kept 1.4–21 seconds, three or more words, 0.55–5.2 words per second and terminal punctuation, rejecting bracketed artifacts, ellipses, invalid waveforms and duplicate PCM. The dialogue pool used 1–21 seconds, at least two words, 0.55–5.6 words per second and at most 100 ms or 5% overlapping speech, whichever was smaller. The public manifest checker validates user input independently of these corpus-specific filters.

## Limits of reproduction

During development, the public sampler replayed the exact historical clip IDs in order for all 960 batches of each continuation when given the original inputs. CPU checks also matched all 880 frozen transcription tensors against the historical full-checkpoint loader for both precision layouts. The 5/4/5 check additionally matched the 128 student and 128 anchor tensors. These checks cover input ordering and initial model state. They do not establish identical optimizer updates across platforms.

The package supplies the compact backbone without a pretrained adapter. It omits the historical intermediate packs, raw corpora, exact source selections and exclusion lists, private training manifests, optimizer state, and the earlier pilot and ranker-fitting pipelines. Use the links above to review each source before reuse. The documented schedules make comparable continuation experiments possible. Exact historical weights also depend on the starting pair, ordered audio and labels, software stack and accelerator behavior. Repeating the commands on new data does not reproduce the published WER.
