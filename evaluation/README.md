# Evaluate Pico Scribe on your recordings

Measure word error rate (WER) and transcription speed on labeled English speech. This command uses one local instance of the [native runtime](../runtime/nano.py). It requires the Windows CUDA setup described in the [usage guide](../USAGE.md#native-setup). Browser and phone results can differ.

## Run a comparison

From the repository root, install the model and native dependencies once.

```sh
python setup_model.py
python -m pip install -r runtime/requirements.txt
```

Create a private `scribe-eval` directory beside the checkout. Put recordings in its `audio/` subdirectory and save one UTF-8 JSON object per line in `dev.jsonl`. Replace the sample words with exactly what each speaker said, including repeated words and corrections.

```jsonl
{"id":"001","audio":"audio/001.wav","text":"I think, I think we should go."}
{"id":"002","audio":"audio/002.wav","text":"The last train leaves at six."}
```

```sh
python -m evaluation ../scribe-eval/dev.jsonl
python -m evaluation ../scribe-eval/dev.jsonl ../scribe-eval/noisy.jsonl --output ../scribe-eval/results.json
```

Each manifest uses paths relative to its own directory. Use forward slashes and keep the recordings inside that directory. WAV and FLAC files can be mono or stereo. Each row needs a unique string ID within its manifest and a transcript with at least one word. Extra metadata such as `speaker` and `split` is ignored. A resolved audio path can appear only once per evaluation. The evaluator checks every input before loading the model.

Only the audio path goes to the recognizer. By default the console shows aggregate scores. The optional JSON report contains **references and transcripts**, clip IDs, timings, error counts and file fingerprints. Use a new output filename each time and keep sensitive reports private. The evaluator makes no network requests.

## Reading the scores

- **Raw WER** compares whitespace-separated tokens exactly, including capitalization and punctuation.
- **Normalized WER** uses Unicode NFKC and case folding, standardizes common curly apostrophes, and counts runs of letters or digits with internal apostrophes. Other punctuation separates words. “I’m here!” and “i'm here” match. “Six” and “6” differ. Repetitions and fillers count. This local convention differs from leaderboard normalizers.
- Both use the minimum number of word insertions, deletions and substitutions per recording. The combined WER is 100 times the sum of those edits divided by all reference words. A missing transcript counts as deletions. Insertions can push WER above 100%.
- **Real-time factor shown as a speed multiplier** divides total audio seconds by the sum of file transcription times. A result of 2× means two seconds of audio per second of processing. Timing includes opening the file, decoding, resampling, voice detection, inference and ranking. It excludes input validation, model startup, scoring and report writing. Validation reads the recordings once and may warm the filesystem cache.
- The main score includes the first recording. The warm speed excludes the first recording of the entire run. One model processes files sequentially in manifest order. A single recording has no separate warm speed.

To compare native runtime builds, run the same held-out recordings in the same order on the same machine. Keep speakers separate from training. Give the GPU a quiet interval, repeat the run and inspect individual errors. Select a second trusted native runtime with `--runtime`. Both runtimes need their own matching model files. To compare external research adapters, use the [PyTorch checkpoint scorer](../training/README.md#compare-and-continue-checkpoints). The native evaluator always uses the packed weights.

```sh
python -m evaluation ../scribe-eval/dev.jsonl --runtime path/to/other/runtime --output ../scribe-eval/checkpoint.json
```

## CPU checks

```sh
python -m unittest discover -s evaluation/tests -v
```

The tests use NumPy and SoundFile from the runtime requirements. They create temporary audio and supply deterministic transcripts to verify scoring, input validation, timing and error handling. They require neither model weights nor CUDA and provide no recognition-quality measurement.
