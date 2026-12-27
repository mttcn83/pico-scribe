"""Build a self-contained offline HTML worker with checksums for Nano.bin."""

import json
from pathlib import Path
from base64 import b64encode
from hashlib import sha256

p = Path(__file__).resolve().parent
reader = (p / "source.js").read_text(encoding="utf8")
studio = p.parents[1] / "studio"
detector = (
    (studio / "speech.js")
    .read_text(encoding="utf8")
    .split("export class Segmenter")[0]
    .replace("export ", "")
)
mark = (
    (studio / "scribe.svg")
    .read_text(encoding="utf8")
    .replace("<svg ", '<svg width="36" height="32" ')
)
model = p.parent / "Nano.bin"
layout = json.loads((p / "native.json").read_bytes())
assets = dict(vocab=json.loads((p / "vocab.json").read_bytes()), parts=[])
prefetch_bytes = max(size for size, _ in layout["blocks"][2:])
with model.open("rb") as f:
    for size, digest in layout["blocks"]:
        start = f.tell()
        chunks = []
        section = sha256()
        # Keep the same 26 model sections. A checksum boundary within the
        # decoder lets its projection tail be verified independently.
        ends = [size]
        if len(assets["parts"]) == 1:
            ends.insert(0, layout["decoder"]["d.encoder_bridge.weight"][0])
        for end in ends:
            while f.tell() < start + end:
                data = f.read(min(start + end - f.tell(), 1048576))
                if not data:
                    raise ValueError("Truncated section")
                section.update(data)
                chunks.append([len(data), sha256(data).hexdigest()])
        if section.hexdigest() != digest:
            raise ValueError("Incorrect packed weights")
        # End-align each layer. Forward expansion must not overwrite unread input.
        pad = prefetch_bytes - size if len(assets["parts"])>=2 else 0
        assets["parts"].append([start, size, chunks, pad])
    if f.read(1):
        raise ValueError("Trailing data")
js = (
    "const readerSource="
    + json.dumps((p / "loader.js").read_text(encoding="utf8"))
    + ";const fastWasm='"
    + b64encode((p / "fast.wasm").read_bytes()).decode()
    + "';const wasm='"
    + b64encode((p / "core.wasm").read_bytes()).decode()
    + "';const assets="
    + json.dumps(assets, separators=(",", ":")).replace("<", "\\u003c")
    + ";\n"
    + reader
    + (p / "worker.js").read_text(encoding="utf8")
)
size = model.stat().st_size
(p.parent / "Nano.html").write_text(
    (p / "layout.html")
    .read_text(encoding="utf8")
    .replace("BIN_BYTES", str(size))
    .replace("BIN_MB", str(round(size / 1e6)))
    .replace("SCRIBE_DETECTOR", detector)
    .replace("SCRIBE_MARK", mark)
    .replace("WORKER_SOURCE", js),
    encoding="utf8",
)
