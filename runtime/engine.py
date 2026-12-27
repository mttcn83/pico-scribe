"""Single-stream Nano encoder and autoregressive decoder on CUDA."""

import copy
import ctypes as c
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from device import Device, P, check

HERE = Path(__file__).resolve().parent
WIDTH = 8
T = 448
H = 1024
D = 768


def blocks(n):
    return (n + 255) // 256


WEIGHTS = HERE / "portable/Nano.bin"
RING = 4
KEEP = 4


def sustained_noise(audio):
    """Detect a high background floor without changing quiet or short clips."""
    count = len(audio) // 320
    if count < 50:
        return False
    x = audio[:count * 320].reshape(-1, 320)
    energy = np.einsum("ij,ij->i", x, x)
    # Require both a high floor and stationary quieter frames. The 10th and
    # 25th percentiles must be within 2 dB, even during continuous speech.
    lo, hi = count // 10, count // 4
    ordered = np.partition(energy, (lo, hi))
    # Reserve the floor for heavy noise (within 10 dB of the mean power).
    return ordered[lo] > energy.mean() * 0.1 and ordered[lo] > ordered[hi] * 0.63


class Engine:
    def __init__(self):
        meta = (HERE / "native.json").read_bytes()
        if (
            hashlib.sha256(meta).hexdigest()
            != "7d65b30696d0e7c0cf67b6210b36b86992d7f3ba1d17153596d21e1d410df3b7"
        ):
            raise ValueError(
                "Wrong native model layout. Use the matching native.json and Nano.bin."
            )
        desc = json.loads(meta)
        self.g = g = Device(HERE / f"speech{WIDTH}.cubin")
        self.enc = desc["encoder"]
        self.precision = desc["precision"]
        self.codecs = {
            6: self.enc,
            5: dict(
                self.enc,
                bits=5,
                group=32,
                data=self.enc["scale"] + 2 * (self.enc["count"] // 32),
            ),
            4: dict(
                self.enc,
                bits=4,
                group=32,
                data=self.enc["scale"] + 2 * (self.enc["count"] // 32),
            ),
        }
        self.layout = [desc["front"], desc["decoder"], self.enc["layout"]]
        self.banks = []
        self.sizes = [n for n, _ in desc["blocks"][2:]]
        self.offsets = []
        self.block_size = max(n + (self.enc["adapter_bytes"] if i < 16 else 0) for i, n in enumerate(self.sizes))
        self.batch_bytes = self.block_size
        self.staging = [g.host(self.batch_bytes) for _ in range(RING)]
        self.file = WEIGHTS.open("rb", buffering=0)
        self.files = [self.file] + [
            WEIGHTS.open("rb", buffering=0) for _ in range(RING - 1)
        ]
        self.pool = ThreadPoolExecutor(
            max_workers=RING, thread_name_prefix="nano-reader", initializer=self._bind_reader
        )
        file = self.file
        try:
            buf = np.empty(1024 * 1024, np.uint8)
            for i, (size, digest) in enumerate(desc["blocks"]):
                h = hashlib.sha256()
                if i < 2:
                    self.boundary = desc["boundary"]
                    if i == 0:
                        front_size = self.layout[0]["pre_encode.out.weight"][0]
                        self.pre_bytes = size - front_size
                        self.pre = g.host(self.pre_bytes)
                    ptr = g.alloc(front_size if i == 0 else self.boundary)
                    if i == 1:
                        self.bridge_bytes = size - self.boundary
                        self.bridge = g.host(self.bridge_bytes)
                    for j in range(0, size, len(buf)):
                        data = buf[: min(len(buf), size - j)]
                        if file.readinto(data) != len(data):
                            raise ValueError("Truncated weights")
                        h.update(data)
                        boundary = front_size if i == 0 else self.boundary
                        split = min(len(data), max(0, boundary - j))
                        if split:
                            g.upload(ptr + j, data[:split])
                        if split < len(data):
                            c.memmove(
                                (self.pre if i == 0 else self.bridge)
                                + split
                                + j
                                - boundary,
                                data.ctypes.data + split,
                                len(data) - split,
                            )
                    if i == 0:
                        self.front = ptr
                        self.mel = g.download(
                            ptr + self.layout[0]["mel"][0],
                            np.empty((128, 257), np.float32),
                        )
                    else:
                        self.decoder = ptr
                        g.quant = {
                            ptr + off: ptr + scale
                            for off, scale in self.layout[1].values()
                            if scale is not None
                        }
                else:
                    fmt = self.codecs[self.precision[i - 2]]
                    packed = fmt["data"] + fmt["count"] * fmt["bits"] // 8
                    pad = self.enc["adapter_bytes"] if i < 18 else 0
                    if size != packed - pad:
                        raise ValueError("Incompatible block size")
                    self.offsets.append(file.tell())
                    addr = g.host(size) if i < 2 + KEEP else self.staging[0]
                    data = (c.c_ubyte * size).from_address(addr)
                    if file.readinto(data) != size:
                        raise ValueError("Truncated encoder")
                    h.update(data)
                    if i < 2 + KEEP:
                        self.banks.append(addr)
                if h.hexdigest() != digest:
                    raise ValueError(f"Corrupt model block {i}")
        except BaseException:
            self.close()
            raise
        if file.read(1):
            self.close()
            raise ValueError("Trailing data in the native weights")
        # At most T acoustic frames, ten extra tokens and six prompt
        # positions. State history retains its original 512-token stride.
        self.kvsize = (T + 10 + 6) * WIDTH * 512 * 4
        # The three phases use the same device allocation. While encoding,
        # all large decoder buffers are dead. Only x, y, z and the low-rank
        # projection must live through creation of the cross-attention cache.
        packed = 2 * self.block_size + 2 * self.enc["count"]
        first = (2 * H + 2304) * T * 4 + T * 16 * 4
        tail = (3 * H + 2 * 2304) * T * 4
        crosssize = max(8 * T * H * 4, 876 * 32 * 256 * 2)
        split = max(self.kvsize * 8, 1752 * 64 * 256 * 2, packed + first)
        decode_bytes = WIDTH * ((5 * H + 2 * 16384 + 16) * 4 + 3072 * 2)
        self.kv = g.alloc(max(split + crosssize + decode_bytes, packed + first + tail))
        self.unpacked = self.kv + 2 * self.block_size
        self.layers = [self.kv, self.kv + self.block_size]
        self.cross = self.kv + split
        self._scratch(self.kv + packed, T, H, 2304, 2304)
        self.feat = self.b
        self.length = g.alloc(4)
        self.state_host = np.zeros(16 + 4 * WIDTH + 3 * WIDTH * 512, dtype=np.int32)
        self.state = g.alloc(self.state_host.nbytes)
        self.temp = g.alloc(65536)
        self.window = np.pad(np.hanning(400).astype(np.float32), 56)
        self.text = copy.copy(self)
        self.text._scratch(self.cross + crosssize, WIDTH, H, 3072, 16384)

    def _scratch(self, addr, n, d, mlp, output_width):
        self.x = addr
        self.y = self.x + n * d * 4
        self.z = self.y + n * d * 4
        self.lora = self.z + n * mlp * 2
        self.q = self.lora + n * 16 * 4
        self.k = self.q + n * d * 4
        self.v = self.k + n * d * 4
        self.a = self.v + n * d * 4
        self.b = self.a + n * output_width * 4

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.g.close()
        for src in self.files:
            src.close()

    def w(self, key):
        i = 2 if key.startswith("e.") else int(key.startswith("d."))
        if i == 1 and self.layout[i][key][0] >= self.boundary:
            return self.kv + self.layout[i][key][0] - self.boundary
        base = (
            (self.unpacked if self.layout[2][key][1] else self.layer)
            if i == 2
            else self.decoder
            if i
            else self.front
        )
        return base + self.layout[i][key][0]

    def features(self, audio):
        n = len(audio)
        if n < 480:
            return None
        frames = n // 160
        if frames > 3500:
            raise ValueError("Audio window exceeds encoder")
        if not hasattr(self, "_fft_plan"):
            theta = np.arange(256) * (-np.pi / 256)
            nz = self.mel != 0
            first = nz.argmax(axis=1)
            last = nz.shape[1] - nz[:, ::-1].argmax(axis=1)
            self._fft_plan = np.concatenate(
                (self.window, np.cos(theta), np.sin(theta), first, last),
                dtype=np.float32,
            )
            assert self._fft_plan.size == 1280
        # The model's 35 s maximum needs only 2.25 MB in the dead KV buffer.
        # One upload includes the window, twiddles, sparse bounds and dither.
        packet = np.empty(1280 + n, dtype=np.float32)
        packet[:1280] = self._fft_plan
        x = packet[1280:]
        np.random.default_rng(n).standard_normal(n, dtype=np.float32, out=x)
        x *= 1e-5
        x += audio
        g = self.g
        g.upload(self.kv, packet)
        g.launch("fft_mel", frames, 256, self.kv, self.w("mel"), self.a, n)
        floor = 1.5 if sustained_noise(audio) else 0.0
        g.launch("normalize_mel", 1, 128, self.a, self.feat, frames, floor)
        return frames

    def conv(self, frames):
        g = self.g
        x = self.feat
        rows, cols = frames, 128
        for idx in (0, 2, 5):
            p = f"pre_encode.conv.{idx}."
            dst = self.kv if idx == 0 else self.cross
            items = ((rows + 1) // 2) * (cols // 2)
            g.launch(
                "subsample",
                items,
                256,
                x,
                dst,
                self.w(p + "weight"),
                self.w(p + "bias"),
                rows,
                cols,
                int(idx == 0),
            )
            rows, cols = (rows + 1) // 2, cols // 2
            if idx == 0:
                x = dst
                continue
            p = f"pre_encode.conv.{idx + 1}."
            g.mm(self.w(p + "weight"), dst, self.kv, items, 256, 256, 14)
            x = self.kv if idx == 2 else self.cross
            g.launch(
                "front_bias", items, 256, self.kv, x, self.w(p + "bias"), int(idx == 5)
            )
        # The subsampler's final input has moved to cross. Reuse the first
        # packed encoder bank for a transient projection before loading it.
        check(
            g.cu.cuMemcpyHtoDAsync_v2(
                P(self.kv), P(self.pre), c.c_size_t(self.pre_bytes), g.stream
            )
        )
        g.mm(self.kv, x, self.x, rows, 4096, D)
        g.launch(
            "addbias",
            blocks(rows * D),
            256,
            self.x,
            self.w("pre_encode.out.bias"),
            rows * D,
            D,
        )
        return rows

    def norm(self, p, n, d):
        self.g.launch("normw", n, 256, self.x, self.z, self.w(p + ".weight"), d)

    def residual(self, p, n, d, scale=1.0):
        bias = self.w(p + ".bias") if p else 0
        self.g.launch(
            "residual", blocks(n * d), 256, self.x, self.y, bias, n * d, d, scale
        )

    def decoder_residual_norm(self, p, n):
        self.g.launch(
            "decoder_residual_norm", n, 256, self.x, self.y, self.z, self.w(p + ".weight")
        )

    def linear(self, p, n, ind, out, dst, adapter=None):
        g = self.g
        g.mm(self.w(p + ".weight"), self.z, dst, n, ind, out)

    def mlp(self, p, n, d, size, encoder):
        gate, up, down = [p + k + "_proj" for k in ("gate", "up", "down")]
        if encoder:
            self.linear(gate, n, d, size, self.a)
            self.linear(up, n, d, size, self.b)
        else:
            w1,w2=self.w(gate+".weight"),self.w(up+".weight")
            g=self.g
            g.launch("gate_short",384,256,self.z,n,w1,g.quant[w1],self.a,w2,g.quant[w2],self.b)
        ga = self.w(gate + ".bias") if encoder else 0
        ub = self.w(up + ".bias") if encoder else 0
        self.g.launch(
            "gated",
            blocks(n * size),
            256,
            self.a,
            self.b,
            self.z,
            ga,
            ub,
            n * size,
            size,
        )
        self.linear(down, n, size, d, self.y)
        if encoder:
            self.residual(down, n, d, 0.5)
        # Decoder residuals are applied together with the next normalization.

    def heads(self, key, data, n, dim, heads, rotary, state=0):
        self.g.launch(
            "headnorm",
            n * heads // 4,
            128,
            data,
            self.w(key + ".weight"),
            dim,
            heads,
            state,
            int(rotary),
        )

    def encode(self, n, start, ptrs):
        g = self.g
        if start == 0:
            g.signal(0, g.stream, g.copy)
        for j, ptr in enumerate(ptrs):
            i = start + j
            slot = i % 2
            self.layer = self.layers[slot]
            if start == 0:
                if j >= 2:
                    g.cu_wait(2 + slot, g.copy)
                g.transfer(self.layer + self.enc["adapter_bytes"], ptr, self.sizes[i])
                g.signal(slot, g.copy, g.stream)
            enc = self.codecs[self.precision[i]]
            g.launch(
                "expand" + str(enc["bits"]),
                enc["count"] // 2048,
                256,
                self.layer + enc["data"],
                self.layer + enc["scale"],
                self.unpacked,
                enc["group"],
            )
            self.norm("e.norm_feed_forward1", n, D)
            self.mlp("e.feed_forward1.", n, D, 2304, True)
            self.norm("e.norm_self_att", n, D)
            a = "e.self_attn."
            for key, dst in [("q", self.q), ("k", self.k), ("v", self.v)]:
                self.linear(
                    a + "linear_" + key,
                    n,
                    D,
                    D,
                    dst,
                    a + key + "_proj" if i >= 16 else None,
                )
                if key != "v":
                    self.heads(a + key + "_norm", dst, n, 96, 8, True)
            g.launch(
                "attend",
                n * 8,
                128,
                self.q,
                self.k,
                self.v,
                self.z,
                96,
                self.length,
                self.state,
                0,
                0,
            )
            self.linear(
                a + "linear_out", n, D, D, self.y, a + "o_proj" if i >= 16 else None
            )
            self.residual(a + "linear_out", n, D)
            self.norm("e.norm_conv", n, D)
            p = "e.conv."
            self.linear(p + "pointwise_conv1", n, D, D * 2, self.a)
            g.launch(
                "glu",
                blocks(n * D),
                256,
                self.a,
                self.b,
                self.w(p + "pointwise_conv1.bias"),
                n * D,
                self.length,
            )
            args = [self.w(p + "depthwise_conv." + key) for key in ("weight", "bias")]
            args += [
                self.w(p + "batch_norm." + key)
                for key in ("running_mean", "running_var", "weight", "bias")
            ]
            g.launch("depth", blocks(n * D), 256, self.b, self.z, *args, n)
            self.linear(p + "pointwise_conv2", n, D, D, self.y)
            self.residual(p + "pointwise_conv2", n, D)
            self.norm("e.norm_feed_forward2", n, D)
            self.mlp("e.feed_forward2.", n, D, 2304, True)
            if start == 0:
                g.record(2 + slot, g.stream)
        if start + len(ptrs) < 24:
            return
        # Materialize the nine once-per-window audio projections after
        # both encoder slots become available. KV starts after this stage.
        check(
            g.cu.cuMemcpyHtoDAsync_v2(
                P(self.kv), P(self.bridge), c.c_size_t(self.bridge_bytes), g.stream
            )
        )
        self.norm("final_norm", n, D)
        self.linear("d.encoder_bridge", n, D, H, self.y)
        g.launch("castw", blocks(n * H), 256, self.y, self.z, n * H)
        for i in range(4):
            p = f"d.layers.{i}."
            off = self.cross + i * 2 * T * H * 4
            a = p + "cross_attention."
            for key, addr in (("k", off), ("v", off + T * H * 4)):
                self.linear(
                    a + key + "_proj",
                    n,
                    H,
                    H,
                    addr,
                    p + "encoder_attn." + key + "_proj",
                )
            self.heads(a + "k_norm", off, n, 128, 8, False)

    def decode(self, prompt):
        g = self.g
        n = 6 if prompt else WIDTH
        g.launch(
            "embedding",
            n * 4,
            256,
            self.w("d.embedding.token_embedding.weight"),
            self.x,
            self.state,
            int(prompt),
            g.quant[self.w("d.embedding.token_embedding.weight")],
        )
        self.norm("d.layers.0.self_norm", n, H)
        for i in range(4):
            p = f"d.layers.{i}."
            a = p + "self_attention."
            keys = ("q","k","v")
            dests = (self.q,self.k,self.v)
            args = []
            for key,dst in zip(keys,dests):
                w=self.w(a + key + "_proj.weight")
                args.extend((w,g.quant[w],dst))
            g.launch("qkv_short",128,256,self.z,n,*args)
            for key, dst in zip(keys,dests):
                heads = 8 if key == "q" else 4
                if key != "v":
                    self.heads(
                        a + key + "_norm",
                        dst,
                        n,
                        128,
                        heads,
                        True,
                        0 if prompt else self.state,
                    )
            cache = self.kv + i * 2 * self.kvsize
            g.launch(
                "kvstore",
                n * 2,
                256,
                cache,
                cache + self.kvsize,
                self.k,
                self.v,
                self.state,
                int(prompt),
            )
            g.launch(
                "attend",
                n * 8,
                128,
                self.q,
                cache,
                cache + self.kvsize,
                self.z,
                128,
                self.length,
                self.state,
                1,
                int(prompt),
            )
            self.linear(a + "o_proj", n, H, H, self.y, p + "self_attn.o_proj")
            self.decoder_residual_norm(p + "cross_norm", n)
            a = p + "cross_attention."
            self.linear(a + "q_proj", n, H, H, self.q, p + "encoder_attn.q_proj")
            self.heads(a + "q_norm", self.q, n, 128, 8, False)
            cross = self.cross + i * 2 * T * H * 4
            g.launch(
                "attend",
                n * 8,
                128,
                self.q,
                cross,
                cross + T * H * 4,
                self.z,
                128,
                self.length,
                self.state,
                0,
                int(prompt),
            )
            self.linear(a + "o_proj", n, H, H, self.y, p + "encoder_attn.o_proj")
            self.decoder_residual_norm(p + "ffn_norm", n)
            self.mlp(p + "ffn.", n, H, 3072, False)
            next_norm = f"d.layers.{i + 1}.self_norm" if i < 3 else "d.final_norm"
            self.decoder_residual_norm(next_norm, n)
        emb = self.w("d.embedding.token_embedding.weight")
        g.mm(
            emb,
            self.z + (5 * H * 2 if prompt else 0),
            self.a,
            1 if prompt else n,
            H,
            16384,
        )
        g.launch("beam_rank", WIDTH * 32, 256, self.a, self.state, self.temp)
        g.launch("beam_step", 1, 256, self.state, self.temp, self.a, self.length)

    def start(self):
        self.g.launch("beam_start", 1, 256, self.state)
        self.text.decode(True)

    def _bind_reader(self):
        # These dedicated threads exit before close releases the CUDA context.
        check(self.g.cu.cuCtxSetCurrent(self.g.ctx))

    def _fill(self, j):
        slot = j % RING
        if j >= RING:
            # The copy completion protects this slot. The inference thread
            # may submit work for every other slot while this one waits.
            check(self.g.cu.cuEventSynchronize(self.g.events[4 + slot]))
        src = self.files[slot]
        start = KEEP + j
        src.seek(self.offsets[start])
        base = self.staging[slot]
        size = self.sizes[start]
        data = (c.c_ubyte * size).from_address(base)
        if src.readinto(data) != size:
            raise ValueError("Short model read")
        return [base]

    def transcribe(self, audio, tokenizer):
        if len(audio) < 480:
            return []
        try:
            # The initial transfers only need the pinned staging buffers.
            # Read into those buffers while computing the input features.
            slots = [self.pool.submit(self._fill, j) for j in range(RING)]
            return self._run(self.features(audio), tokenizer, slots)
        except BaseException:
            # Never reuse a slot if a read or an asynchronous transfer failed.
            self.close()
            raise

    def _run(self, feat, tokenizer, slots):
        g = self.g
        n = self.conv(feat)
        # Set one 32-bit element on the compute stream without waiting on the host.
        check(g.cu.cuMemsetD32Async(P(self.length), c.c_uint(n), c.c_size_t(1), g.stream))
        bucket = next(x for x in (64, 128, 192, 256, 448) if n <= x)
        g.once((bucket, 0), lambda: self.encode(bucket, 0, self.banks))
        g.record(2, g.stream)
        g.record(3, g.stream)
        for j, start in enumerate(range(KEEP, 24)):
            slot = j % RING
            ptrs = slots[slot].result()
            # Reuse only the bank from two layers ago. The next transfer
            # can run during the computation of the current layer.
            bank = start % 2
            g.cu_wait(2 + bank, g.copy)
            pad = self.enc["adapter_bytes"] if start < 16 else 0
            g.transfer(self.layers[bank] + pad, ptrs[0], self.sizes[start])
            g.signal(4 + slot, g.copy, g.stream)
            if start + RING < 24:
                slots[slot] = self.pool.submit(self._fill, j + RING)
            g.once(
                (bucket, bank, self.precision[start], start >= 16, start == 23),
                lambda start=start, ptrs=ptrs: self.encode(bucket, start, ptrs),
            )
            g.record(2 + bank, g.stream)
        g.once("prompt", self.start)
        g.decode_until_done(lambda: self.text.decode(False), self.state)
        g.launch("beam_finalize", 1, 256, self.state, self.temp)
        words = g.download(self.state, self.state_host)
        ids = words[16 + 4 * WIDTH + 2 * WIDTH * 512 :].reshape(WIDTH, 512)
        scores = words.view(np.float32)[16 + 2 * WIDTH : 16 + 3 * WIDTH]
        lengths = words[16 + 3 * WIDTH : 16 + 4 * WIDTH]
        options = []
        for row, score, count in zip(ids, scores, lengths):
            if count <= 0 or score <= -1e8:
                continue
            text = tokenizer.decode(
                row[6 : 6 + count].tolist(), skip_special_tokens=True
            ).strip()
            options.append((text, float(score), int(count)))
        return options
