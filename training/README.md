# Fine-tune Pico Scribe locally

Pico Scribe v1.1.0-preview.1 ships a single 312,306,176-byte transcription pack with no embedded adapters. The training tools reconstruct its frozen weights and train a separate rank-16 LoRA checkpoint. You can compare checkpoints on your own recordings and continue a run without changing the deployed model.

**Deployment limit.** The compact native and browser engines cannot load these research checkpoints. Training and scoring use PyTorch. Their performance and memory use differ from the packaged recognizer. See [training history and attribution](PROVENANCE.md) for the earlier experiments and data sources.

## Set up and verify the compact pack

From the repository root in a fresh Python 3.12 environment, install the release assets and the CPU dependencies. Skip the first command if the model is already installed.

```sh
python setup_model.py
python -m pip install -r training/requirements-cpu.txt
python -m unittest discover -s training/tests -v
python -m training verify
python -m training.tests.release
```

Verification checks the metadata binding in `engine.py`, all 26 weight blocks and the file length. It also initializes 128 external FP32 matrices (1,769,472 parameters). A fresh adapter uses randomly initialized A factors and zero B factors, so its initial update is zero. No adapter download is needed. The release test reloads a modified temporary checkpoint, rejects one with a mismatched base fingerprint and verifies that the installed pack stays unchanged.

### Full training environment

Install a PyTorch wheel suitable for your system first. The tested training stack used PyTorch 2.14.1 with CUDA 13.0. A CPU wheel works for the smoke check. The training command requires a CUDA device with BF16 support.

```sh
python -m pip install -r training/requirements.txt
python -m training verify --smoke
```

The smoke check runs a CPU forward and backward pass, checks gradients on all student tensors, verifies the weights stayed fixed and tests saving and reloading a temporary PEFT checkpoint. By default it uses a generated tone. Its loss is a software check and carries no transcription-quality information. Supply `--data ../scribe-training/train.jsonl` to use the first training clip instead. This can take a few minutes on a laptop.

Once dependencies and release assets are present, the commands run offline. They load architecture and tokenizer metadata from the local runtime without fetching the original full-size model. Training expands the compact weights to BF16 in memory, so its RAM and VRAM requirements exceed inference.

## Prepare your own English speech

Use recordings you have permission to train on. Keep the audio, manifests and run directories outside the checkout. A manifest contains the full transcript. Even an opaque speaker ID can link clips across runs. If you need to [report a problem](../SECURITY.md), reproduce it with a made-up sentence and a fresh speaker ID.

The commands below use a sibling directory named `scribe-training`. Create UTF-8 `train.jsonl` and `dev.jsonl` files there, with one object per line. Use accurate human transcripts. No recordings are bundled.

```jsonl
{"id":"rec-01","audio":"audio/001.wav","text":"We should leave at six.","split":"train","speaker":"reader-a"}
{"id":"rec-02","audio":"audio/002.flac","text":"I think, I think that's right.","split":"train","speaker":"reader-b"}
```

- Use unique string IDs. Preserve spelling, capitalization, punctuation, spoken repetitions and corrections. Omit control tokens and alignment markup.
- Use a relative file path with forward slashes under the manifest directory. Each WAV or FLAC file should contain a complete 1–21 second utterance. Audio may be mono or stereo at 8–192 kHz. The loader averages stereo channels and resamples to mono 16 kHz.
- Set `speaker` to a stable string across splits. Use `null` or omit it if the speaker is unknown. Unknown speakers cannot be checked for overlap.
- Give training rows the explicit split `train`. Put held-out rows in a separate file using `dev`, `validation` or `test`. The optional `--held-out` file is used only to check separation.
- The optional `pool` field defaults to `main`. Use `auxiliary` for a second source and `dialogue` for conversational examples. Dialogue sampling requires both other pools. A single main pool is sufficient for ordinary fine-tuning.

```sh
python -m training check-data --data ../scribe-training/train.jsonl --held-out ../scribe-training/dev.jsonl
```

This reads each file, checks durations and sample ranges, and rejects silence, duplicate IDs, duplicate decoded audio and overlap of known speakers, IDs or audio between splits. Matching exact waveform hashes cannot catch every re-encoding, excerpt or shared speaker. Keep related recordings, sessions and speakers together when constructing splits. The audit reports counts and fingerprints. Training repeats the audit and rechecks every waveform as it is loaded.

## Train an adapter

```sh
python -m training train --data ../scribe-training/train.jsonl --held-out ../scribe-training/dev.jsonl --output ../scribe-training/runs/local
```

Start with a fresh output directory. The default schedule saves `s0320`, `s0640` and `s0960`. For a small corpus, shorten the run with `--steps` and `--save-every` to limit repeated exposure. The last step always saves a checkpoint. If GPU memory is tight, reduce `--max-batch` and `--batch-seconds`. These affect the optimization trajectory.

`settings.json` records the hyperparameters and model and manifest fingerprints. `progress.jsonl` records aggregate loss, gradient norm, learning rate, sample counts, hours, elapsed time, peak PyTorch allocation and checkpoint hashes. No training recordings or transcripts are copied into the run. Each checkpoint is a PEFT seed for a new continuation. Optimizer moments and sampler position are not saved.

Use a separate development set to compare checkpoints under the same decoding settings and text normalization. Inspect substitutions, omissions, repeated words, punctuation and difficult audio. Loss alone cannot establish an improvement in word error rate. Keep your final test set out of model selection.

### Optional supervision for mid-sentence starts

Use `train --anchor-body` if you have manually checked excerpts that begin between words. Listen across each cut and confirm the first word is intact, the preceding word is absent and the transcript matches the entire retained audio. Keep the original spelling, case and punctuation. The trainer accepts finished excerpts and does no automated alignment or cutting.

Mark only verified training excerpts with the JSON boolean `verified_cut` and a distinct `parent_id` for the original recording. For example, these two training rows mix a complete recording and an excerpt.

```jsonl
{"id":"r1","audio":"r1.wav","text":"Let's try again.","split":"train","speaker":"a"}
{"id":"r2-cut","audio":"r2-cut.wav","text":"before the rain started.","split":"train","speaker":"b","pool":"auxiliary","parent_id":"r2","verified_cut":true}
```

Provide a separate `--held-out` manifest with different speakers and recordings. This option requires stable speaker IDs on both splits. Give held-out excerpts their original `parent_id` and omit the training marker. Keep original recordings and all their excerpts on one side of the split. Exclude the original version of each training cut from the training manifest. The audit checks declared IDs, sources, speakers and audio hashes. Only your review can establish word alignment.

```sh
python -m training train --anchor-body --data ../scribe-training/train.jsonl --held-out ../scribe-training/dev.jsonl --output ../scribe-training/runs/focused --teacher 0.92 --aux-fraction 0.47 --augmentation 0.25 --lr 0.000012 --steps 560 --save-every 560 --random-seed 8911
```

The example targets a 47% excerpt share when the auxiliary pool contains only cuts and no dialogue pool is present. Only the marker controls the loss. The first two supervised token positions of a marked row receive five times the usual weight and a 90% label, 10% clean-teacher target. These are tokenizer positions and may cover parts of words. Prompt, padding and end tokens receive no extra emphasis. Every other supervised position uses the configured teacher fraction, which must be strictly between zero and one. The loss divides by the sum of token weights.

Without `--anchor-body`, the extra metadata is ignored and the original objective applies. For a CPU preflight of the optional annotations, call `training.data.audit` with the two manifest paths and `anchor_body=True`. The ordinary `check-data` command checks the base schema. With PyTorch installed, `python -m unittest training.tests.test_focus` checks values and gradients on CPU. Compare first-word errors and full-utterance WER on the same held-out clips before adopting a checkpoint.

## Compare and continue checkpoints

Use the same held-out clips and order for both runs. These commands use greedy CPU decoding with the training model and print aggregate raw and normalized word error rates. Labels stay with the scorer. Audio must follow the 1–21 second training format. The [scoring definitions](../evaluation/README.md#reading-the-scores) are shared with the native evaluator. The native beam search, voice detector and ranker are outside this test.

```sh
python -m training.score ../scribe-training/dev.jsonl
python -m training.score ../scribe-training/dev.jsonl --seed ../scribe-training/runs/local/s0960
python -m training verify --seed ../scribe-training/runs/local/s0960
python -m training train --seed ../scribe-training/runs/local/s0960 --data ../scribe-training/train.jsonl --held-out ../scribe-training/dev.jsonl --output ../scribe-training/runs/continued
```

Keep `adapter_config.json`, `adapter_model.safetensors` and `native.sha256` together. The last file binds the checkpoint to the exact metadata and weight block hashes used in training. The original Hugging Face model has different weights. Use the local reconstruction for faithful checkpoint comparisons.

## Legacy embedded adapters

`python -m training export` only supports older runtime layouts with embedded FP32 LoRA ranges. It requires a local matching runtime and its original `--seed`. The command rejects compact packs before creating any output. No legacy files are required for the workflow above.

Run `python -m training train --help` for schedule controls.
