import ctypes
from pathlib import Path

import torch
from torch import nn

LIBRARY = Path(__file__).resolve().parents[1] / "dist/gguf/liblarge.so"


def native():
    if not LIBRARY.exists() or not Path("/proc/cpuinfo").exists():
        return None
    if "avx_vnni" not in Path("/proc/cpuinfo").read_text().split():
        return None
    dll = ctypes.CDLL(str(LIBRARY))
    integer, pointer = ctypes.c_int, ctypes.c_void_p
    dll.correction.argtypes = [integer] * 2 + [pointer] * 2
    dll.correction.restype = None
    dll.project.argtypes = [integer] * 4 + [pointer] * 5
    dll.project.restype = integer
    return dll


class Matrix(nn.Module):
    def __init__(self, w, scale, bias, conv, lib):
        super().__init__()
        self.n, self.k = w.shape[0] * 16, w.shape[1] * 4
        if (
            w.shape != (self.n // 16, self.k // 4, 16, 4)
            or w.dtype != torch.int8
            or scale.shape != (self.n,)
            or scale.dtype != torch.float32
        ):
            raise ValueError("Unexpected matrix layout")
        if (
            not w.is_contiguous()
            or not scale.is_contiguous()
            or w.device.type != "cpu"
            or scale.device.type != "cpu"
            or not 0 < self.n <= 16384
            or not 0 < self.k <= 8192
            or self.k % 8
        ):
            raise ValueError("Invalid projection storage")
        self.register_buffer("packed", w)
        self.register_buffer("scale", scale)
        self.register_buffer("bias", bias)
        self.conv = conv
        self.lib = lib
        if lib:
            self.offset = torch.empty(self.n, dtype=torch.int32)
            lib.correction(self.n, self.k, w.data_ptr(), self.offset.data_ptr())

    def unpack(self):
        return self.packed.transpose(1, 2).contiguous().view(self.n, self.k)

    def forward(self, x):
        if self.conv:
            x = x.transpose(1, 2)
        if x.shape[-1] != self.k or x.dtype != torch.float32 or x.device.type != "cpu":
            raise ValueError("Invalid projection input")
        shape = x.shape[:-1] + (self.n,)
        x = x.contiguous().view(-1, self.k)
        if self.lib:
            y = torch.empty((x.size(0), self.n), dtype=torch.float32)
            rc = self.lib.project(
                x.size(0),
                self.n,
                self.k,
                min(8, torch.get_num_threads()),
                x.data_ptr(),
                self.packed.data_ptr(),
                self.scale.data_ptr(),
                self.offset.data_ptr(),
                y.data_ptr(),
            )
            if rc:
                raise RuntimeError(f"Projection failed ({rc})")
        else:
            peak = x.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
            q = (x * (torch.full_like(peak, 127.0) / peak)).round().clamp_(-127, 127)
            y = (q @ self.unpack().float().T) * (peak / 127) * self.scale
        if self.bias is not None:
            y.add_(self.bias)
        y = y.view(shape)
        return y.transpose(1, 2) if self.conv else y


class TokenRows(nn.Module):
    """Share the vocabulary matrix with the output head, gathering just the input rows."""

    def __init__(self, head):
        super().__init__()
        self.register_buffer("packed", head.packed, persistent=False)
        self.register_buffer("scale", head.scale, persistent=False)
        self.width = head.k

    def forward(self, ids):
        flat = ids.flatten()
        v = self.packed[flat // 16, :, flat % 16, :].reshape(-1, self.width)
        return (v.float() * self.scale[flat, None]).reshape(*ids.shape, self.width)
