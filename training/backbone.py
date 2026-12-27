"""Rebuild the frozen transcription backbone from a validated deployment pack."""

from __future__ import annotations

import numpy as np

from .layout import group_size, require


def name_for(key, layer=None):
    if layer is not None:
        name = key.removeprefix("e.").replace("conv.batch_norm.", "conv.norm.")
        for src, dst in (("linear_out", "o_proj"), ("linear_q", "q_proj"),
                         ("linear_k", "k_proj"), ("linear_v", "v_proj")):
            name = name.replace("self_attn." + src + ".", "self_attn." + dst + ".")
        return f"model.encoder.layers.{layer}." + name
    if key == "d.encoder_bridge.weight":
        return "model.multi_modal_projector.linear.weight"
    if key.startswith("d."):
        name = key[2:]
        for src, dst in (
            ("embedding.token_embedding.", "embed_tokens."),
            ("final_norm.", "norm."),
            (".self_attention.", ".self_attn."),
            (".cross_attention.", ".encoder_attn."),
            (".self_norm.", ".input_layernorm."),
            (".cross_norm.", ".post_attention_layernorm."),
            (".ffn_norm.", ".final_layernorm."),
            (".ffn.", ".mlp."),
        ):
            name = name.replace(src, dst)
        return "model.decoder." + name
    name = (key.replace("final_norm.", "out_norm.")
            .replace("pre_encode.conv.", "subsampler.layers.")
            .replace("pre_encode.out.", "subsampler.linear."))
    return "model.encoder." + name


def unpack_planes(buf, bits):
    """Convert interleaved byte planes to signed quantized weights."""
    group_size(bits)
    planes = buf.reshape(-1, bits, 32).astype(np.uint16)
    out = np.empty((len(planes), 8, 32), np.int16)
    for lane in range(8):
        byte, shift = divmod(bits * lane, 8)
        piece = planes[:, byte] >> shift
        if shift + bits > 8:
            piece |= planes[:, byte + 1] << (8 - shift)
        out[:, lane] = (piece & ((1 << bits) - 1)).astype(np.int16) - (1 << (bits - 1))
    return out.reshape(-1)


def expand(data, enc, bits, layer):
    import torch
    count, group = enc["count"], group_size(bits)
    offset = enc["scale"] - (enc["adapter_bytes"] if layer < 16 else 0)
    scales = np.frombuffer(data, "<f2", count // group, offset)
    require(np.isfinite(scales).all(), "Non-finite encoder scales")
    payload = np.frombuffer(data, "u1", offset=offset + scales.nbytes)
    require(len(payload) == count * bits // 8, f"Bad encoder payload in layer {layer}")
    result = torch.empty(count, dtype=torch.bfloat16)
    tile = 2048 * 256
    for i in range(0, count, tile):
        q = unpack_planes(payload[i * bits // 8:(i + tile) * bits // 8], bits)
        x = q.astype(np.float32).reshape(-1, group)
        x *= scales[i // group:i // group + len(x), None]
        result[i:i+q.size].copy_(torch.from_numpy(x.ravel()))
    return result


def build_model(runtime):
    """Initialize the architecture locally, then replace every transcription tensor."""
    import torch
    from transformers import AutoConfig, AutoModelForSpeechSeq2Seq
    cfg = AutoConfig.from_pretrained(
        runtime.root / "metadata", local_files_only=True, trust_remote_code=False
    )
    require(cfg.model_type == "cohere_asr_v2", "Expected Cohere ASR v2")
    # Discard initializer randomness. The absent alignment head is only used for timestamps.
    with torch.random.fork_rng(devices=[]):
        model = AutoModelForSpeechSeq2Seq.from_config(cfg, dtype=torch.bfloat16)
    model.alignment_head = None
    model.eval()
    model.tie_weights()
    require(model.get_input_embeddings().weight is model.get_output_embeddings().weight,
            "Unexpected untied token embeddings")
    state = model.state_dict()
    expected = {name for name in state
                if name != "proj_out.weight" and not name.endswith(".num_batches_tracked")}
    loaded = set()

    def set_weight(name, x):
        require(name in expected and name not in loaded, f"Unexpected or repeated {name}")
        dest = state[name]
        require(dest.numel() == x.numel() and dest.dtype == torch.bfloat16,
                f"Unexpected transcription weight {name}")
        dest.copy_(x.reshape(dest.shape))
        loaded.add(name)

    def raw(data, name, offset):
        size = state[name].numel()
        require(0 <= offset and offset + 2 * size <= len(data), f"Bad BF16 bounds at {name}")
        values = np.frombuffer(data, "<u2", size, offset).copy()
        set_weight(name, torch.from_numpy(values).view(torch.bfloat16))

    layout = runtime.layout
    enc = layout["encoder"]
    with torch.no_grad():
        for i, data in runtime.blocks():
            if i == 0:
                for key, (offset, shape) in layout["front"].items():
                    if key == "mel":
                        continue
                    name = name_for(key)
                    require(list(state[name].shape) == shape, f"Bad frontend tensor {name}")
                    raw(data, name, offset)
            elif i == 1:
                for key, (offset, scale) in layout["decoder"].items():
                    if ".lora_" in key:
                        continue
                    name = name_for(key)
                    if scale is None:
                        raw(data, name, offset)
                        continue
                    shape = state[name].shape
                    require(len(shape) == 2 and scale == offset + shape.numel(),
                            f"Bad decoder quantization bounds at {name}")
                    q = np.frombuffer(data, np.int8, shape.numel(), offset).reshape(shape)
                    s = np.frombuffer(data, "<f4", shape[0], scale)
                    require(np.isfinite(s).all(), f"Non-finite scales at {name}")
                    set_weight(name, torch.from_numpy(q * s[:, None]))
            else:
                layer = i - 2
                x = expand(data, enc, layout["precision"][layer], layer)
                removed = enc["adapter_bytes"] if layer < 16 else 0
                covered = 0
                for key, (offset, encoded) in sorted(enc["layout"].items(), key=lambda kv: kv[1][0]):
                    if ".lora_" in key:
                        continue
                    name = name_for(key, layer)
                    if encoded:
                        require(offset == 2 * covered, f"Discontinuous encoder layout at {name}")
                        count = state[name].numel()
                        set_weight(name, x[covered:covered+count])
                        covered += count
                    else:
                        raw(data, name, offset - removed)
                require(covered == enc["count"], f"Missing encoder values in layer {layer}")
                del x
            del data
    require(loaded == expected, f"Unassigned tensors: {sorted(expected-loaded)[:3]}")
    require(len(loaded) == 880, "Unrecognized transcription architecture")
    return model
