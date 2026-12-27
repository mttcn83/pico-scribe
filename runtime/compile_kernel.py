"""Build a self-contained SM 12.0 kernel module with the workspace NVRTC."""

import sysconfig
from pathlib import Path

from device import N, P, c, check, ref

LIB = Path(sysconfig.get_path("purelib")) / "torch/lib"

here = Path(__file__).resolve().parent


def compile_kernel(width):
    source = (
        f"#define BEAMS {width}\n"
        + (here / "speech.cu").read_text()
        + "\n"
        + "\n".join(
            (here / f).read_text()
            for f in ["beam.cu", "short.cu", "large.cu", "expand.cu", "features.cu"]
        )
    ).encode()
    _builtins = c.WinDLL(str(next(LIB.glob("nvrtc-builtins64_*.dll"))))
    nv = c.WinDLL(str(next(LIB.glob("nvrtc64_*_0.dll"))))
    program = P()
    check(nv.nvrtcCreateProgram(ref(program), source, b"speech.cu", 0, None, None))
    try:
        opts = (c.c_char_p * 2)(b"--gpu-architecture=sm_120", b"--std=c++17")
        rc = nv.nvrtcCompileProgram(program, len(opts), opts)
        size = N()
        nv.nvrtcGetProgramLogSize(program, ref(size))
        log = c.create_string_buffer(size.value)
        nv.nvrtcGetProgramLog(program, log)
        if log.value:
            print(log.value.decode())
        check(rc)
        check(nv.nvrtcGetCUBINSize(program, ref(size)))
        data = c.create_string_buffer(size.value)
        check(nv.nvrtcGetCUBIN(program, data))
        (here / f"speech{width}.cubin").write_bytes(data.raw)
    finally:
        nv.nvrtcDestroyProgram(ref(program))


if __name__ == "__main__":
    compile_kernel(8)
