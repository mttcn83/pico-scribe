"""Local speech transcription with the full encoder and decoder."""

import tempfile
from pathlib import Path

import numpy as np
import torch
from gguf import GGMLQuantizationType, GGUFReader
from torch import nn
from transformers import (
    AutoConfig,
    AutoModelForSpeechSeq2Seq,
    AutoProcessor,
    GenerationConfig,
)

from .convert import FILES, LARGE_SHA, digest
from .matrix import Matrix, TokenRows, native


class Original:
    def __init__(self, folder):
        if digest(folder / "model.safetensors") != LARGE_SHA:
            raise ValueError("Unexpected upstream weights")
        self.processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            folder, local_files_only=True, dtype=torch.float32
        ).eval()

    @torch.inference_mode()
    def transcribe(self, audio):
        if (
            not isinstance(audio, np.ndarray)
            or audio.dtype != np.float32
            or audio.ndim != 1
            or not 480 <= audio.size <= 480000
            or not np.isfinite(audio).all()
        ):
            raise ValueError(
                "Expected a finite mono float32 clip of 30 ms to 30 s at 16 kHz"
            )
        if not np.any(audio):
            return ""
        inputs = self.processor.apply_transcription_request(
            audio=audio, language="en", transcript_mode="verbatim"
        )
        ids = self.model.generate(**inputs.to("cpu", dtype=torch.float32))
        return self.processor.decode(
            ids[0].cpu().tolist(), skip_special_tokens=True
        ).strip()


LARGE_GGUF_SHA = "60a8eba07ce54e6c8e0d34c4cc30342d78d3dcd6f67431d622a9fbbdffeeff37"


def load_network(folder, reader, lib):
    config = AutoConfig.from_pretrained(folder, local_files_only=True)
    with torch.device("meta"):
        net = AutoModelForSpeechSeq2Seq.from_config(config, dtype=torch.float32)
    net.alignment_head = None
    net.generation_config = GenerationConfig.from_pretrained(
        folder, local_files_only=True
    )
    tensors = {t.name: t for t in reader.tensors}

    def take(name):
        t = tensors.pop(name)
        x = torch.from_numpy(t.data)
        if t.tensor_type == GGMLQuantizationType.BF16:
            return x.view(torch.bfloat16).float()
        return x

    model = net.model
    values = {}
    for name, layer in list(model.named_modules()):
        if name.endswith("rotary_emb"):
            model.set_submodule(name, type(layer)(layer.config))
        key = name + ".weight"
        if key + ".scale" not in tensors:
            continue
        weight = take(key)
        scale = take(key + ".scale")
        bias = take(name + ".bias") if name + ".bias" in tensors else None
        module = Matrix(weight, scale, bias, isinstance(layer, nn.Conv1d), lib)
        if isinstance(layer, nn.Embedding):
            net.proj_out = module
            model.set_submodule(name, TokenRows(module))
        else:
            if not isinstance(layer, (nn.Linear, nn.Conv1d)):
                raise TypeError(name)
            model.set_submodule(name, module)
    for name, v in model.state_dict().items():
        if name in tensors:
            values[name] = (
                take(name)
                .reshape(v.shape)
                .to(torch.float32 if v.is_floating_point() else v.dtype)
            )
        elif name not in values and v.device.type == "meta":
            raise ValueError("Missing weight " + name)
    if tensors:
        raise ValueError("Unused tensors")
    model.load_state_dict(values, strict=False, assign=True)
    if any(t.is_meta for t in (*net.parameters(), *net.buffers())):
        raise ValueError("Uninitialized parameters")
    return net.eval()


class Large(Original):
    def __init__(self, path):
        path = Path(path).resolve(strict=True)
        initial = path.stat()
        if digest(path) != LARGE_GGUF_SHA:
            raise ValueError("Unexpected Pico Scribe Large GGUF")
        self.reader = GGUFReader(path, mode="c")
        after = path.stat()
        if (
            initial.st_ino != after.st_ino
            or initial.st_size != after.st_size
            or initial.st_ctime_ns != after.st_ctime_ns
        ):
            raise ValueError("GGUF changed during loading")
        with tempfile.TemporaryDirectory() as folder:
            for name in FILES:
                target = Path(folder) / name
                target.parent.mkdir(exist_ok=True, parents=True)
                target.write_text(self.reader.get_field("pico.file." + name).contents())
            self.processor = AutoProcessor.from_pretrained(
                folder, local_files_only=True
            )
            self.model = load_network(folder, self.reader, native())
