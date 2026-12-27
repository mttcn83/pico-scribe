"""Compare local adapter checkpoints using greedy CPU decoding on labeled clips."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
from zipfile import BadZipFile

from safetensors import SafetensorError
from evaluation.evaluate import evaluate
from .layout import Runtime


@contextmanager
def research_model(runtime):
    import torch
    from transformers import AutoProcessor, GenerationConfig
    from .data import read_audio
    from .fit import attach

    torch.set_num_threads(3)
    torch.manual_seed(0)
    metadata = runtime.root / "metadata"
    proc = AutoProcessor.from_pretrained(metadata, local_files_only=True, trust_remote_code=False)
    model, _ = attach(runtime, torch.device("cpu"), teacher=False)
    config = GenerationConfig.from_pretrained(
        metadata, local_files_only=True, num_beams=1, do_sample=False
    )

    @torch.inference_mode()
    def transcribe(path):
        inputs = proc.apply_transcription_request(
            audio=read_audio(path), language="en", transcript_mode="verbatim"
        ).to("cpu", dtype=torch.bfloat16)
        tokens = model.generate(**inputs, generation_config=config)
        return proc.decode(tokens, skip_special_tokens=True,
                           audio_chunk_index=inputs["audio_chunk_index"])[0]

    yield transcribe


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path, help="Held-out JSONL of labeled 1–21 second recordings")
    p.add_argument("--runtime", type=Path, default=Path("runtime"))
    p.add_argument("--seed", type=Path, help="Local training checkpoint. Omit for the compact baseline.")
    args = p.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1", USE_HUB_KERNELS="NO")
    try:
        runtime = Runtime(args.runtime, args.seed)
        results = evaluate([args.manifest], runtime, factory=research_model)
        summary = results["summary"]
        print(json.dumps({
            "decoder": "PyTorch greedy CPU",
            "runtime": runtime.report(),
            "manifest_sha256": results["runs"][0]["sha256"],
            "clips": summary["clips"],
            "raw": summary["raw"],
            "normalized": summary["normalized"],
        }, indent=2))
    except (ImportError, OSError, ValueError, RuntimeError, KeyError, BadZipFile, SafetensorError) as exc:
        p.exit(1, f"Scoring failed: {exc}\n")


if __name__ == "__main__":
    main()
