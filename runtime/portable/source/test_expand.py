"""Verify every BF16 weight and raw parameter in both offline WebAssembly builds."""

from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

HERE = Path(__file__).resolve().parent
verify = r"""
const fs=require('node:fs'), crypto=require('node:crypto');
(async()=>{
const desc=JSON.parse(fs.readFileSync('native.json'));
const {instance}=await WebAssembly.instantiate(fs.readFileSync(process.argv[1]));
const m=instance.exports;
m._initialize();
const file=fs.openSync('../Nano.bin','r');
let offset=0, hashes=[];
for(let i=0;i<26;i++){
  const [size]=desc.blocks[i];
  if(i>=2){
    const p=m.bank()+29491200+desc.encoder.scale-size;
    const bytes=Buffer.from(m.memory.buffer,p,size);
    if(fs.readSync(file,bytes,0,size,offset)!==size)throw Error('short layer');
    m.expand_block(i-2);
    const h = crypto.createHash('sha256');
    h.update(Buffer.from(m.memory.buffer,m.bank(),29491200));
    h.update(Buffer.from(m.memory.buffer,m.bank()+29491200,desc.encoder.scale));
    hashes.push(h.digest('hex'));
  }
  offset+=size;
}
fs.closeSync(file);
console.log(JSON.stringify(hashes));
})().catch(e=>{console.error(e);process.exitCode=1});
"""


def expected():
    desc = json.loads((HERE / "native.json").read_bytes())
    with (HERE.parent / "Nano.bin").open("rb") as f:
        for i, (size, digest) in enumerate(desc["blocks"]):
            buf = f.read(size)
            assert sha256(buf).hexdigest() == digest
            if i < 2:
                continue
            bits = desc["precision"][i - 2]
            group = 64 if bits == 6 else 32
            tail = desc["encoder"]["scale"]
            scales = np.frombuffer(buf, "<f2", 14745600 // group, tail)
            data = np.frombuffer(buf, "u1", offset=tail + scales.nbytes).reshape(
                -1, bits, 32
            )
            h = sha256()
            for j in range(0, len(data), 1024):
                block = data[j : j + 1024].astype(np.uint16)
                unpack = np.empty((len(block), 8, 32), np.int16)
                for k in range(8):
                    byte, shift = divmod(bits * k, 8)
                    v = block[:, byte] >> shift
                    if shift + bits > 8:
                        v |= block[:, byte + 1] << (8 - shift)
                    unpack[:, k] = (v & ((1 << bits) - 1)).astype(np.int16) - (
                        1 << (bits - 1)
                    )
                weight = unpack.reshape(-1, group).astype(np.float32)
                start = j * 256 // group
                weight *= scales[start : start + len(weight), None]
                v = weight.view(np.uint32)
                h.update(((v + 32767 + ((v >> 16) & 1)) >> 16).astype("<u2").tobytes())
            h.update(buf[:tail])
            yield h.hexdigest()
        assert not f.read(1)


if __name__ == "__main__":
    reference = list(expected())
    for module in ["core.wasm", "fast.wasm"]:
        actual = json.loads(check_output(["node", "-e", verify, module], cwd=HERE))
        assert len(actual) == len(reference) == 24
        for layer, pair in enumerate(zip(reference, actual)):
            assert pair[0] == pair[1], (module, layer)
        print(module, "matched all 24 blocks")
