"""Rank-16 continuation on a frozen, dequantized transcription backbone."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

import numpy as np
from peft import LoraConfig, get_peft_model
from safetensors.numpy import save_file
import torch
import torch.nn.functional as F
from transformers import AutoProcessor

from .backbone import build_model
from .data import augment, batches
from .focus import anchor_body_loss
from .layout import BASE, CONFIG, RANK, REPO, TARGETS, WEIGHTS, digest, load_adapter, require

SPECIAL_IDS = [13764, 7, 4, 5, 221, 62]
EOS = 3


def attach(runtime, device, teacher):
    base = build_model(runtime).to(device)
    base.config._name_or_path = REPO
    base.name_or_path = REPO
    cfg = LoraConfig(r=RANK, lora_alpha=32, target_modules=TARGETS, bias="none")
    model = get_peft_model(base, cfg)
    if teacher:
        model.add_adapter("anchor", deepcopy(cfg))
    model.set_adapter("default")
    # Dropout stays off and BatchNorm statistics stay frozen. Gradients still flow.
    model.eval()
    named = dict(model.named_parameters())
    students = {}
    with torch.no_grad():
        for name, array in runtime.seed.tensors.items():
            initial = torch.from_numpy(array.copy())
            for adapter in (("default", "anchor") if teacher else ("default",)):
                key = name.removesuffix(".weight") + f".{adapter}.weight"
                param = named[key]
                require(param.shape == initial.shape and param.dtype == torch.float32,
                        f"Unexpected PEFT parameter shape or type: {key}")
                param.copy_(initial)
                if adapter == "default":
                    students[name] = param
    check_trainable(model, students)
    return model, students


def check_trainable(model, students):
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    require(len(students) == 128 and trainable == {id(p) for p in students.values()},
            "Expected exactly the 128 FP32 student adapter tensors to be trainable")


def prepare_batch(runtime, args):
    proc = AutoProcessor.from_pretrained(
        runtime.root / "metadata", local_files_only=True, trust_remote_code=False
    )
    prompt = proc.apply_chat_template(
        [{"role": "user", "content": [
            {"type": "text", "language": "en", "transcript_mode": "verbatim"}
        ]}],
        tokenize=False,
    )

    def prepare(rows, step):
        rng = random.Random(args.random_seed + step * 2389)
        audios = [r.load() for r in rows]
        text = [prompt + r.text + "<|endoftext|>" for r in rows]

        def encode(samples):
            return proc(
                audio=samples, text=text, output_labels=True, sampling_rate=16000,
                padding=True, return_tensors="pt",
            )

        clean = encode(audios) if args.teacher else None
        augmented = [
            augment(x.copy(), rng.randrange(1 << 31)) if rng.random() < args.augmentation else x
            for x in audios
        ]
        inputs = encode(augmented)
        labels = inputs["labels"]
        require((inputs["decoder_input_ids"][:, :6] == torch.tensor(SPECIAL_IDS)).all(),
                "Unexpected decoder prompt")
        require((labels[:, :5] == -100).all() and ((labels == EOS).sum(dim=1) == 1).all(),
                "Unexpected supervision mask or end token")
        require(labels.shape[1] <= 512, "Transcript exceeds 512 decoder positions")
        if clean is not None:
            require(torch.equal(labels, clean["labels"]), "Clean and augmented labels disagree")
        if getattr(args, "anchor_body", False):
            return inputs, clean, [r.verified_cut for r in rows]
        return inputs, clean

    return prepare


def objective(model, device, weight, inputs, clean, verified=None):
    # The teacher shares the frozen base and retains the starting adapter.
    if verified is not None:
        require(clean is not None and 0 < weight < 1, "Focused training needs a clean teacher")
    if weight:
        with torch.no_grad():
            model.set_adapter("anchor")
            clean = clean.to(device, dtype=torch.bfloat16)
            labels = clean.pop("labels")
            teacher = F.softmax(
                model(**clean, use_cache=False).logits[labels != -100].float(), dim=-1
            )
        model.set_adapter("default")
    inputs = inputs.to(device, dtype=torch.bfloat16)
    labels = inputs.pop("labels")
    valid = labels != -100
    logits = model(**inputs, use_cache=False).logits[valid].float()
    if not weight:
        return F.cross_entropy(logits, labels[valid])
    logp = F.log_softmax(logits, dim=-1)
    if verified is not None:
        return anchor_body_loss(logp, labels, teacher, weight, verified, EOS)
    return ((1 - weight) * F.nll_loss(logp, labels[valid])
            - weight * (teacher * logp).sum(dim=-1).mean())


def save_checkpoint(runtime, students, dest):
    require(not dest.exists(), f"Checkpoint already exists: {dest.name}")
    arrays = {name: p.detach().cpu().numpy() for name, p in students.items()}
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / dest.name
        stage.mkdir()
        (stage / CONFIG).write_bytes(runtime.seed.config)
        if runtime.compact:
            (stage / BASE).write_text(runtime.meta_sha, encoding="ascii")
        save_file(arrays, str(stage / WEIGHTS), metadata={"format": "pt"})
        candidate = load_adapter(stage, runtime.slots, native_sha=runtime.meta_sha if runtime.compact else None)
        for key, value in arrays.items():
            require(np.array_equal(value, candidate.tensors[key]), f"Bad saved parameter: {key}")
        stage.rename(dest)
    return candidate.sha256


def smoke(runtime, row, args):
    """Perform an actual CPU forward and backward pass with no optimizer step."""
    generated = row is None
    if generated:
        # Exercise the processor and loss without a sample recording.
        phase = np.arange(16000) * (2 * np.pi * 220 / 16000)
        tone = (0.15 * np.sin(phase)).astype(np.float32)
        row = SimpleNamespace(text="Test signal.", load=tone.copy)
    torch.manual_seed(args.random_seed)
    device = torch.device("cpu")
    prepare = prepare_batch(runtime, args)
    model, students = attach(runtime, device, args.teacher)
    loss = objective(model, device, args.teacher, *prepare([row], 1))
    require(torch.isfinite(loss), "Non-finite loss")
    loss.backward()
    check_trainable(model, students)
    require(all((p.grad is not None) == p.requires_grad for p in model.parameters()),
            "Unexpected gradient coverage")
    grad = torch.nn.utils.clip_grad_norm_(list(students.values()), 1, error_if_nonfinite=True)
    require(grad > 0, "Expected nonzero gradient")
    for name, p in students.items():
        require(np.array_equal(p.detach().numpy(), runtime.seed.tensors[name]),
                "Smoke check unexpectedly changed a weight")
    with TemporaryDirectory() as temp:
        checksum = save_checkpoint(runtime, students, Path(temp) / "probe")
    return {
        "input": "generated tone" if generated else "first training example",
        "device": "cpu", "loss": loss.item(), "gradient_norm": grad.item(),
        "gradient_tensors": len(students), "optimizer_steps": 0,
        "roundtrip_sha256": checksum,
    }


def learning_rate(args, step):
    warm = min(1, step / min(64, max(1, args.steps * 0.13)))
    return args.lr * warm * (0.25 + 0.75 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))


def train(runtime, rows, audit, args):
    device = torch.device("cuda")
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
            "Training requires a BF16-capable CUDA device. Use verify --smoke for a CPU check.")
    require(not args.output.exists(), "Choose a new output folder")
    torch.manual_seed(args.random_seed)
    prepare = prepare_batch(runtime, args)
    draws = batches(rows, args)
    rows = next(draws)
    model, students = attach(runtime, device, args.teacher)
    params = list(students.values())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01, fused=True)
    settings = {k: v for k, v in vars(args).items() if type(v) in (int, float)}
    if args.anchor_body:
        settings["anchor_body"] = True
    provenance = {
        "settings": settings, "data": audit, "runtime": runtime.report(),
        "torch": torch.__version__, "settings_sha256": digest(json.dumps(settings, sort_keys=True).encode()),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "settings.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    counts = Counter()
    cuts_seen = 0
    seconds = sumloss = 0
    start = time.perf_counter()
    with (
        (args.output / "progress.jsonl").open("x", encoding="utf-8") as log,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        pending = pool.submit(prepare, rows, 1)
        for step in range(1, args.steps + 1):
            items, values = rows, pending.result()
            if step < args.steps:
                rows = next(draws)
                pending = pool.submit(prepare, rows, step + 1)
            lr = learning_rate(args, step)
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            loss = objective(model, device, args.teacher, *values)
            if step == 1:
                check_trainable(model, students)
            require(torch.isfinite(loss), "Non-finite loss")
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
            opt.step()
            sumloss += loss.item()
            counts.update(r.pool for r in items)
            if args.anchor_body:
                cuts_seen += sum(r.verified_cut for r in items)
            seconds += sum(r.duration for r in items)
            save = step % args.save_every == 0 or step == args.steps
            if step == 1 or step % 20 == 0 or save:
                info = dict(step=step, seen=dict(counts), hours=round(seconds / 3600, 4),
                            lr=lr, loss=loss.item(), mean=sumloss / step, grad=grad.item(),
                            elapsed_s=round(time.perf_counter() - start, 2),
                            peak_allocated_bytes=torch.cuda.max_memory_allocated())
                if args.anchor_body:
                    info["verified_cuts_seen"] = cuts_seen
                if save:
                    folder = args.output / f"s{step:04d}"
                    info["adapter_sha256"] = save_checkpoint(runtime, students, folder)
                print(json.dumps(info), file=log, flush=True)
                print(json.dumps(info), flush=True)
