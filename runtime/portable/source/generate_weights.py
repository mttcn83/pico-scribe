"""Generate typed views of native.bin without copying or converting the tensors."""

import json
from pathlib import Path




def encoder_sizes(layout):
    """Bound each read to the exact compressed layer passed to the browser."""
    enc = layout["encoder"]
    widths = layout["precision"]
    blocks = layout["blocks"][2:]
    if len(widths) != 24 or len(blocks) != 24:
        raise ValueError("Expected 24 encoder layers")
    if any(type(b) is not int or b not in (4, 5, 6) for b in widths):
        raise ValueError("Expected integer layer precision of 4, 5 or 6 bits")
    if (enc["count"], enc["scale"], enc["adapter_bytes"]) != (14745600, 55680, 0):
        raise ValueError("Expected adapter-free encoder")
    if any(".lora_" in k for k in (*layout["decoder"], *enc["layout"])):
        raise ValueError("Unexpected adapter")
    if (enc["bits"], enc["group"], enc["data"]) not in (
        (6, 64, 516480), (5, 32, 977280), (4, 32, 977280),
    ):
        raise ValueError("Unsupported encoder scale layout")
    for i, (bits, (size, _)) in enumerate(zip(widths, blocks, strict=True)):
        group = 64 if bits == 6 else 32
        scales = 2 * (enc["count"] // group)
        prefix = enc["scale"]
        if size != prefix + scales + bits * enc["count"] // 8:
            raise ValueError(f"Unexpected packed size in {bits}-bit layer {i}")
    return max(size for size, _ in blocks)


def width_masks(layout):
    # Compile-time constants avoid a per-weight branch or a runtime table.
    return [
        f"#define NANO_{b}_MASK 0x{sum(1 << i for i, bit in enumerate(layout['precision']) if bit == b):06x}u"
        for b in (4, 5)
    ]


def generate(layout):
    front, decoder, *blocks = (size for size, _ in layout["blocks"])
    # The bridge and BF16 cross-attention projections run only during begin().
    # All scales and autoregressive tensors must remain resident.
    hot = layout["decoder"]["d.encoder_bridge.weight"][0]
    if not 0 < hot < decoder or hot % 16:
        raise ValueError("Invalid decoder split")
    for name, (offset, scale) in layout["decoder"].items():
        transient = name == "d.encoder_bridge.weight" or name.endswith(
            (".cross_attention.k_proj.weight", ".cross_attention.v_proj.weight")
        )
        if transient != (offset >= hot) or (scale is not None and scale >= hot):
            raise ValueError(f"Unsupported decoder placement for {name}")
    enc = layout["encoder"]
    nbytes = enc["count"] * 2
    packed = encoder_sizes(layout)
    lines = [
        "// Generated from native.json by generate_weights.py.",
        f"#define FRONT_BYTES {front}",
        f"#define CROSS_BYTES {decoder - hot}",
        f"static unsigned char decoder[{hot}] __attribute__((aligned(16)));",
        f"#define TAIL_BYTES {enc['scale']}",
        f"#define BANK_BYTES {nbytes + enc['scale']}",
        f"#define PACKED_BYTES {packed}",
        *width_masks(layout),
    ]

    def view(name, data, offset, stride=0, dtype=None):
        if data == "decoder" and offset >= hot:
            data, offset = "cross_weights", offset - hot
        if dtype is None:
            dtype = "float" if name == "mel" else "W"
        symbol = name.removesuffix(".weight").replace(".", "_")
        address = f"{data} + {offset}"
        if stride:
            symbol += "(i)"
            address += f" + (i) * {stride}"
        lines.append(f"#define {symbol} (({dtype} *)({address}))")

    for key, (offset, _) in layout["front"].items():
        view(key, "front", offset)
    for key, (offset, large) in enc["layout"].items():
        view(key, "layer", offset if large else nbytes + offset)

    # The K/V projections are in a separate BF16 region with its own stride.
    # Derive the stride for each view, including the float32 channel scales.
    dec = layout["decoder"]
    for key in dec:
        if key.startswith("d.layers."):
            if not key.startswith("d.layers.0."):
                continue
            group = [dec[key.replace(".0.", f".{i}.")] for i in range(4)]
            name = key.replace(".layers.0.", ".")
        else:
            group = [dec[key]]
            name = key
        for channel, offsets in enumerate(zip(*group)):
            if all(value is None for value in offsets):
                continue
            stride = offsets[1] - offsets[0] if len(group) > 1 else 0
            if any(value != offsets[0] + i * stride for i, value in enumerate(offsets)):
                raise ValueError(f"Inconsistent decoder stride for {key}")
            if channel == 1:
                view(
                    name.removesuffix(".weight") + "_scale",
                    "decoder",
                    offsets[0],
                    stride,
                    "float",
                )
            else:
                dtype = "int8_t" if group[0][1] is not None else None
                view(name, "decoder", offsets[0], stride, dtype)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    native = json.loads((here / "native.json").read_text(encoding="utf-8"))
    (here / "weights.h").write_text(generate(native), encoding="utf-8", newline="\n")
