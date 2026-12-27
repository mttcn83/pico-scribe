"""A fresh process for one panel. Only file-to-text time is recorded."""

import hashlib
import os
import sys
import time
from contextlib import ExitStack, closing
from pathlib import Path

from .gpu_memory import Dedicated
from .metrics import normalized
from .protocol import MANIFEST, NATIVE, REFERENCES, ROOT, manifest, require, write


def reference(name):
    import soundfile as sf
    import torch

    torch.set_num_threads(4)
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    repo, revision, _, _ = REFERENCES[name]
    cls = AutoModelForSpeechSeq2Seq
    if name == "parakeet-v2":
        from transformers import ParakeetForTDT as cls

    processor = AutoProcessor.from_pretrained(
        repo, revision=revision, local_files_only=True
    )
    model = (
        cls.from_pretrained(
            repo, revision=revision, dtype=torch.bfloat16, local_files_only=True
        )
        .cuda()
        .eval()
    )

    @torch.inference_mode()
    def transcribe(path):
        audio, sr = sf.read(path, dtype="float32")
        options = {}
        if name in ("stock-nano", "cohere-2"):
            inputs = processor.apply_transcription_request(
                audio=audio, language="en", transcript_mode="verbatim"
            )
        else:
            inputs = processor(
                audio, sampling_rate=sr, return_tensors="pt", return_attention_mask=True
            )
            if name == "whisper-turbo":
                options = {"language": "en", "task": "transcribe"}
        ids = model.generate(**inputs.to("cuda", dtype=torch.bfloat16), **options)
        if hasattr(ids, "sequences"):
            ids = ids.sequences
        if isinstance(ids, tuple):
            ids = ids[0]
        return processor.decode(ids[0].cpu().tolist(), skip_special_tokens=True).strip()

    torch.cuda.synchronize()
    return transcribe, torch.cuda.synchronize


def run(name, panel, iteration, data, target):
    os.environ.update(
        HF_HUB_OFFLINE="1", USE_HUB_KERNELS="NO", HF_HUB_DISABLE_TELEMETRY="1"
    )
    import jiwer
    import psutil
    import soundfile as sf

    warmup, *rows = manifest()
    selected = [row for row in rows if row["panel"] == panel]
    require(
        len(selected) == 128 and not target.exists(),
        "Unexpected panel or existing result",
    )
    calls = []
    hypotheses = []
    with ExitStack() as stack:
        if name == NATIVE:
            sys.path.insert(0, str(ROOT / "runtime"))
            from nano import Transcriber

            meter = stack.enter_context(closing(Dedicated()))
            infer = stack.enter_context(Transcriber())
            synchronize = None  # Native transcribe returns the final CPU string.
        else:
            infer, synchronize = reference(name)
            meter = stack.enter_context(closing(Dedicated()))
        samples = [meter.read()]
        infer(data / (warmup["id"] + ".flac"))
        if synchronize:
            synchronize()
        samples.append(meter.read())
        for row in selected:
            path = data / (row["id"] + ".flac")
            require(sf.info(path).frames == row["frames"], "Recording length changed")
            start = time.perf_counter()
            text = infer(path)
            if synchronize:
                synchronize()
            elapsed = time.perf_counter() - start
            samples.append(meter.read())
            calls.append(
                {
                    "id": row["id"],
                    "time": elapsed,
                    "transcript_sha256": hashlib.sha256(
                        text.encode("utf8")
                    ).hexdigest(),
                }
            )
            hypotheses.append(normalized(text))
        require(
            all(s is not None and s > 0 for s in samples),
            "Missing dedicated GPU samples",
        )
        # Reference words are used only for scoring, after all inference.
        references = [
            normalized((data / (row["id"] + ".txt")).read_text(encoding="utf8"))
            for row in selected
        ]
        scored = jiwer.process_words(references, hypotheses)
        peak = psutil.Process().memory_info().peak_wset
        write(
            target,
            {
                "id": name,
                "panel": panel,
                "pass": iteration,
                "manifest_sha256": MANIFEST,
                "calls": calls,
                "words": scored.hits + scored.substitutions + scored.deletions,
                "errors": scored.insertions + scored.substitutions + scored.deletions,
                "ram_bytes": peak,
                "gpu_samples": len(samples),
                "vram_bytes": max(samples),
            },
        )


if __name__ == "__main__":
    model_id, group, repetition, folder, output = sys.argv[1:]
    run(model_id, group, int(repetition), Path(folder), Path(output))
