"""Build Pico Scribe Large from the pinned full model."""

import argparse
import hashlib
from pathlib import Path

import gguf

UPSTREAM = "e7a14c47621a0b2f905fe22e42f601ac0e218201"
LARGE_SHA = "fa297096a0ca09110b7d21c89a8987ed5e8bfbd377809221dd45f0da11319e30"
FILES = (
    "config.json",
    "generation_config.json",
    "processor_config.json",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "alignment_tokenizer/tokenizer.json",
    "alignment_tokenizer/tokenizer_config.json",
)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def large(src, out):
    import torch
    from transformers import AutoModelForSpeechSeq2Seq

    if digest(src / "model.safetensors") != LARGE_SHA:
        raise ValueError("Unexpected full Cohere weights")
    torch.set_num_threads(6)
    m = AutoModelForSpeechSeq2Seq.from_pretrained(
        src, dtype=torch.bfloat16, local_files_only=True
    ).eval()
    w = gguf.GGUFWriter(out, "pico-scribe-large")
    w.add_name("Pico Scribe Large")
    w.add_author("mttcn83")
    w.add_version("1.1.0-gguf.beta.1")
    w.add_license("other")
    w.add_license_name("Apache-2.0 upstream, CC BY-NC 4.0 on original contributions")
    w.add_source_url("https://huggingface.co/CohereLabs/cohere-transcribe-2.0")
    w.add_string("pico.source.sha256", LARGE_SHA)
    w.add_string("pico.layout", "i8-16x4-v1")
    w.add_uint32("pico.sample_rate", 16000)
    for name in FILES:
        w.add_string("pico.file." + name, (src / name).read_text())
    w.add_string("pico.revision", UPSTREAM)
    for name, val in m.model.state_dict().items():
        x = val.detach().contiguous()
        if x.ndim == 2 or (x.ndim == 3 and x.shape[-1] == 1):
            a = x.view(x.shape[0], -1).float()
            rows, k = a.shape
            if rows % 16 or k % 4:
                raise ValueError(f"Unaligned projection {name}")
            scale = (a.abs().amax(dim=1) / 127).clamp_min(1e-15)
            q = (a / scale[:, None]).round_().clamp_(-127, 127).to(torch.int8)
            q = q.view(rows // 16, 16, k // 4, 4).transpose(1, 2).contiguous()
            w.add_tensor(name, q.numpy())
            w.add_tensor(name + ".scale", scale.numpy())
        elif x.is_floating_point():
            w.add_tensor(
                name,
                x.bfloat16().view(torch.int16).numpy(),
                raw_dtype=gguf.GGMLQuantizationType.BF16,
            )
        else:
            w.add_tensor(name, x.reshape(-1).to(torch.int32).numpy())
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a new output path")
    large(args.source, args.output)
    print(digest(args.output), args.output.name, args.output.stat().st_size)
