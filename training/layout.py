"""Validate a deployment pack and its external or legacy embedded LoRA weights."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import math
import zipfile

import numpy as np
from safetensors import deserialize
from safetensors.numpy import save

REPO = "CohereLabs/cohere-transcribe-2.0-nano"
REVISION = "d99838e261282b5198596c33d7a106ca66230ff0"
TARGETS = r".*(decoder\.layers\.\d+|encoder\.layers\.(1[6-9]|2[0-3]))\..*\.(q_proj|v_proj|k_proj|o_proj)"
RANK = 16
PACK = Path("portable/Nano.bin")
PORTABLE_META = Path("portable/source/native.json")
CONFIG = "adapter_config.json"
WEIGHTS = "adapter_model.safetensors"
BASE = "native.sha256"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def file_hash(path):
    h = sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class Slot:
    name: str
    offset: int | None
    shape: tuple[int, int]

    @property
    def size(self):
        return 4 * math.prod(self.shape)


def layout_slots(layout):
    """External tensors have no pack offset. Legacy offsets are block-relative."""
    compact = layout["encoder"]["adapter_bytes"] == 0
    slots = [[] for _ in layout["blocks"]]
    for enc in (False, True):
        table = layout["encoder"]["layout"] if enc else layout["decoder"]
        layers = range(16, 24) if enc else range(4)
        side = "encoder" if enc else "decoder"
        width = 768 if enc else 1024
        used = set()
        for layer in layers:
            block = layer + 2 if enc else 1
            for attn in (("self_attn",) if enc else ("self_attn", "encoder_attn")):
                for proj in "qkvo":
                    kv = not enc and attn == "self_attn" and proj in "kv"
                    out = 512 if kv else width
                    for factor, shape in (("A", (RANK, width)), ("B", (out, RANK))):
                        suffix = f"{attn}.{proj}_proj.lora_{factor}.weight"
                        native = ("e." if enc else f"d.layers.{layer}.") + suffix
                        name = f"base_model.model.model.{side}.layers.{layer}.{suffix}"
                        if compact:
                            slots[block].append(Slot(name, None, shape))
                            continue
                        offset, flag = table[native]
                        require(flag is (False if enc else None), f"Bad dtype for {native}")
                        used.add(native)
                        slots[block].append(Slot(name, offset, shape))
        require(used == {k for k in table if ".lora_" in k}, "Unknown adapter entries")
    require(sum(map(len, slots)) == 128, "Expected 128 adapter matrices")
    if compact:
        return slots
    for index, group in enumerate(slots):
        group.sort(key=lambda item: item.offset)
        end = 0
        for slot in group:
            require(end <= slot.offset and slot.offset % 4 == 0, "Overlapping adapter")
            if index >= 18:
                require(end == slot.offset, "Non-contiguous encoder adapter")
            end = slot.offset + slot.size
            require(end <= layout["blocks"][index][0], "Adapter outside model")
        if index >= 18:
            require(end == layout["encoder"]["adapter_bytes"], "Bad encoder prefix")
    return slots


@dataclass
class Adapter:
    config: bytes
    tensors: dict[str, np.ndarray]
    sha256: str


def fresh_adapter(slots, random_seed):
    """Initialize as a zero update: uniform A with fan-in scaling and B = 0."""
    cfg = dict(peft_type="LORA", r=RANK, lora_alpha=32, bias="none",
               base_model_name_or_path=REPO, target_modules=TARGETS, revision=REVISION)
    rng = np.random.default_rng(random_seed)
    values = {}
    for group in slots:
        for slot in group:
            if slot.name.endswith(".lora_A.weight"):
                limit = 1 / math.sqrt(slot.shape[1])
                x = rng.uniform(-limit, limit, slot.shape).astype("<f4")
            else:
                x = np.zeros(slot.shape, "<f4")
            values[slot.name] = x
    data = save(values, metadata={"format": "pt"})
    return Adapter(json.dumps(cfg, indent=2).encode(), values, digest(data))


def load_adapter(path, slots, *, native_sha=None):
    """A zip is read in memory. No extraction, pickle loading or remote code."""
    limits = {CONFIG: 1 << 20, WEIGHTS: 16 << 20}
    if native_sha:
        limits[BASE] = 128
    files = {}
    if path.is_dir():
        for name, maximum in limits.items():
            p = path / name
            require(0 < p.stat().st_size <= maximum, f"Invalid size for {name}")
            files[name] = p.read_bytes()
    else:
        with zipfile.ZipFile(path) as archive:
            for name, maximum in limits.items():
                require(archive.namelist().count(name) == 1, f"Expected one {name} at zip root")
                require(0 < archive.getinfo(name).file_size <= maximum, f"Invalid size for {name}")
                files[name] = archive.read(name)
    if native_sha:
        require(files[BASE].strip() == native_sha.encode(),
                "External adapter was trained against a different native.json")
    cfg = json.loads(files[CONFIG])
    for key, expected in (
        ("peft_type", "LORA"), ("r", RANK), ("lora_alpha", 32), ("bias", "none"),
        ("base_model_name_or_path", REPO), ("target_modules", TARGETS),
    ):
        require(cfg.get(key) == expected, f"Unsupported PEFT field {key}")
    require(cfg.get("revision") in (None, REVISION), "Incompatible model revision")
    for key in (
        "rank_pattern", "alpha_pattern", "use_dora", "use_rslora", "fan_in_fan_out",
        "lora_bias", "lora_dropout", "use_bdlora", "use_qalora", "layer_replication",
        "modules_to_save", "alora_invocation_tokens", "trainable_token_indices",
        "target_parameters", "exclude_modules", "layers_to_transform",
    ):
        require(not cfg.get(key), f"Unsupported PEFT option {key}")
    items = dict(deserialize(files[WEIGHTS]))
    expected_keys = {slot.name for group in slots for slot in group}
    require(set(items) == expected_keys, "Missing or unexpected PEFT matrices")
    values = {}
    for group in slots:
        for slot in group:
            item = items[slot.name]
            require(item["dtype"] == "F32" and tuple(item["shape"]) == slot.shape,
                    f"Wrong dtype or shape for {slot.name}")
            x = np.frombuffer(item["data"], "<f4").reshape(slot.shape)
            require(np.isfinite(x).all(), f"Non-finite adapter tensor {slot.name}")
            values[slot.name] = x
    return Adapter(files[CONFIG], values, digest(files[WEIGHTS]))


def group_size(bits):
    require(bits in (4, 5, 6), "Expected 4, 5 or 6 bits per encoder weight")
    return 64 if bits == 6 else 32


class Runtime:
    """A source runtime must bind its metadata, block hashes and matching seed."""

    def __init__(self, folder, seed=None, random_seed=5251):
        self.root = Path(folder).resolve(strict=True)
        self.raw = (self.root / "native.json").read_bytes()
        self.layout = json.loads(self.raw)
        self.meta_sha = digest(self.raw)
        portable = self.root / PORTABLE_META
        if portable.exists():
            require(portable.read_bytes() == self.raw, "Portable and native metadata disagree")
        self.engine = (self.root / "engine.py").read_bytes()
        require(self.engine.count(self.meta_sha.encode()) == 1,
                "engine.py does not bind this native.json")
        d = self.layout
        require(len(d["blocks"]) == 26 and len(d["precision"]) == 24, "Unexpected layer count")
        enc = d["encoder"]
        self.compact = enc["adapter_bytes"] == 0
        decoder_bytes = 94140416 if self.compact else 98072576
        require([n for n, _ in d["blocks"][:2]] == [6704640, decoder_bytes],
                "Unexpected front or decoder layout")
        expected = (14745600, 55680, 0) if self.compact else (14745600, 448896, 393216)
        require((enc["count"], enc["scale"], enc["adapter_bytes"]) == expected,
                "Unexpected encoder format")
        for i, bits in enumerate(d["precision"]):
            size = enc["scale"] + 2 * (enc["count"] // group_size(bits)) + enc["count"] * bits // 8
            if i < 16:
                size -= enc["adapter_bytes"]
            require(d["blocks"][i+2][0] == size, f"Bad block size for encoder {i}")
        self.slots = layout_slots(d)
        require(self.compact or seed is not None, "Legacy embedded runtime requires a matching --seed")
        if seed is None:
            self.seed = fresh_adapter(self.slots, random_seed)
        else:
            self.seed = load_adapter(
                Path(seed), self.slots, native_sha=self.meta_sha if self.compact else None
            )
        self.pack_sha = None

    def blocks(self):
        """Check every source byte and compare any embedded adapter to its seed."""
        h = sha256()
        with (self.root / PACK).open("rb") as stream:
            for i, (size, expected) in enumerate(self.layout["blocks"]):
                data = stream.read(size)
                require(len(data) == size and digest(data) == expected, f"Damaged model block {i}")
                h.update(data)
                for slot in self.slots[i]:
                    if slot.offset is None:
                        continue
                    raw = data[slot.offset:slot.offset+slot.size]
                    require(raw == self.seed.tensors[slot.name].tobytes(),
                            f"PEFT seed does not match Nano.bin at {slot.name}")
                yield i, data
                del data
            require(not stream.read(1), "Trailing model bytes")
        self.pack_sha = h.hexdigest()

    def verify(self):
        for _, data in self.blocks():
            del data
        return self.report()

    def report(self):
        require(self.pack_sha, "Model has not been fully verified")
        return {
            "pack_sha256": self.pack_sha,
            "native_sha256": self.meta_sha,
            "adapter_storage": "external" if self.compact else "embedded",
            "seed_sha256": self.seed.sha256,
            "precision": self.layout["precision"],
            "adapter_tensors": len(self.seed.tensors),
            "adapter_parameters": sum(x.size for x in self.seed.tensors.values()),
        }
