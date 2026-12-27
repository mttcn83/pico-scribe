"""Small CUDA driver wrapper. All transient storage comes from a fixed arena."""

import ctypes as c

P = c.c_void_p
N = c.c_size_t
ref = c.byref


class ConditionalParams(c.Structure):
    """CUgraphNodeParams for a CUDA driver WHILE node on a 64-bit host."""

    _fields_ = [
        ("node_type", c.c_uint32),
        ("reserved", c.c_uint32 * 3),
        ("handle", c.c_uint64),
        ("condition_type", c.c_uint32),
        ("body_count", c.c_uint32),
        ("bodies", c.POINTER(P)),
        ("context", P),
        ("reserved_tail", c.c_uint64 * 26),
    ]


assert c.sizeof(ConditionalParams) == 256


def check(code):
    if code:
        raise RuntimeError(f"CUDA error {code}")


class Device:
    def __init__(self, cubin):
        self.cu = c.WinDLL("nvcuda.dll")
        self.stream = P()
        self.copy = P()
        self.module = P()
        self.graphs = {}
        self.quant = {}
        self.pinned = []
        self.buffers = []
        self.events = []
        self.allocated = 0
        self.kernels = {}
        self.ctx = P()
        cu = self.cu
        check(cu.cuInit(0))
        count = c.c_int()
        check(cu.cuDeviceGetCount(ref(count)))
        major, minor = c.c_int(), c.c_int()
        for ordinal in range(count.value):
            check(cu.cuDeviceComputeCapability(ref(major), ref(minor), ordinal))
            if (major.value, minor.value) == (12, 0):
                self.ordinal = ordinal
                break
        else:
            raise RuntimeError(
                "Nano needs SM 12.0 for native inference. Open the included Nano.html on this device."
            )
        check(cu.cuDevicePrimaryCtxRetain(ref(self.ctx), self.ordinal))
        check(cu.cuCtxSetCurrent(self.ctx))
        check(cu.cuStreamCreate(ref(self.stream), 1))
        check(cu.cuStreamCreate(ref(self.copy), 1))
        check(cu.cuModuleLoadData(ref(self.module), cubin.read_bytes()))
        for i in range(10):
            ev = P()
            # Reader events use blocking host waits instead of spinning.
            check(cu.cuEventCreate(ref(ev), 3 if i >= 4 else 2))
            self.events.append(ev)

    def close(self):
        if not self.ctx:
            return
        cu = self.cu
        cu.cuCtxSetCurrent(self.ctx)
        if self.stream:
            cu.cuStreamSynchronize(self.stream)
        if self.copy:
            cu.cuStreamSynchronize(self.copy)
        for graph in self.graphs.values():
            cu.cuGraphExecDestroy(graph)
        if self.module:
            cu.cuModuleUnload(self.module)
        for ev in self.events:
            cu.cuEventDestroy_v2(ev)
        for p in self.buffers:
            cu.cuMemFree_v2(p)
        for p in self.pinned:
            cu.cuMemFreeHost(p)
        if self.stream:
            cu.cuStreamDestroy_v2(self.stream)
        if self.copy:
            cu.cuStreamDestroy_v2(self.copy)
        cu.cuDevicePrimaryCtxRelease_v2(self.ordinal)
        self.ctx = None

    def __del__(self):
        if getattr(self, "ctx", None):
            self.close()

    def alloc(self, n):
        p = P()
        check(self.cu.cuMemAlloc_v2(ref(p), N(n)))
        self.allocated += n
        self.buffers.append(p)
        return p.value

    def host(self, n):
        p = P()
        check(self.cu.cuMemAllocHost_v2(ref(p), N(n)))
        self.pinned.append(p)
        return p.value

    def sync(self):
        check(self.cu.cuStreamSynchronize(self.stream))

    def upload(self, dst, src):
        check(
            self.cu.cuMemcpyHtoDAsync_v2(
                P(dst), P(src.ctypes.data), N(src.nbytes), self.stream
            )
        )
        self.sync()

    def download(self, src, arr):
        check(
            self.cu.cuMemcpyDtoHAsync_v2(
                P(arr.ctypes.data), P(src), N(arr.nbytes), self.stream
            )
        )
        self.sync()
        return arr

    def launch(self, name, grid, threads, *args):
        if name not in self.kernels:
            fn = P()
            check(self.cu.cuModuleGetFunction(ref(fn), self.module, name.encode()))
            self.kernels[name] = fn
        vals = [c.c_float(v) if type(v) is float else c.c_uint64(v) for v in args]
        argv = (P * len(vals))(*(c.addressof(v) for v in vals))
        if type(grid) == int:
            grid = (grid, 1, 1)
        check(
            self.cu.cuLaunchKernel(
                self.kernels[name], *grid, threads, 1, 1, 0, self.stream, argv, None
            )
        )

    def mm(self, w, x, dst, rows, in_dim, out_dim, output=0):
        if w in self.quant:
            self.launch(
                "shortq",
                out_dim // 16,
                256,
                w,
                x,
                dst,
                rows,
                in_dim,
                out_dim,
                self.quant[w],
            )
        else:
            self.launch(
                "gemm",
                (out_dim // 64, (rows + 63) // 64, 1),
                128,
                w,
                x,
                dst,
                rows,
                in_dim,
                out_dim,
                int(output == 14),
            )

    def once(self, name, fn):
        cu = self.cu
        if name not in self.graphs:
            self.sync()
            graph = P()
            executable = P()
            check(cu.cuStreamBeginCapture_v2(self.stream, 1))
            try:
                fn()
            finally:
                check(cu.cuStreamEndCapture(self.stream, ref(graph)))
            try:
                check(
                    cu.cuGraphInstantiateWithFlags(
                        ref(executable), graph, c.c_uint64(0)
                    )
                )
            finally:
                cu.cuGraphDestroy(graph)
            self.graphs[name] = executable
        check(cu.cuGraphLaunch(self.graphs[name], self.stream))

    def decode_until_done(self, fn, state):
        """Run the autoregressive loop on the GPU until beam search finishes."""
        cu = self.cu
        if "decode" not in self.graphs:
            self.sync()
            graph, node, child, executable = P(), P(), P(), P()
            handle = c.c_uint64()
            check(cu.cuGraphCreate(ref(graph), 0))
            try:
                # Reset the loop condition to true on each graph launch.
                check(
                    cu.cuGraphConditionalHandleCreate(
                        ref(handle), graph, self.ctx, 1, 1
                    )
                )
                params = ConditionalParams(
                    node_type=13,
                    handle=handle.value,
                    condition_type=1,
                    body_count=1,
                    context=self.ctx,
                )
                check(cu.cuGraphAddNode(ref(node), graph, None, N(0), ref(params)))
                body = P(params.bodies[0])
                check(
                    cu.cuStreamBeginCaptureToGraph(
                        self.stream, body, None, None, N(0), 1
                    )
                )
                try:
                    fn()
                    self.launch("beam_continue", 1, 1, state, handle.value)
                finally:
                    check(cu.cuStreamEndCapture(self.stream, ref(child)))
                check(
                    cu.cuGraphInstantiateWithFlags(
                        ref(executable), graph, c.c_uint64(0)
                    )
                )
            finally:
                cu.cuGraphDestroy(graph)
            self.graphs["decode"] = executable
        check(cu.cuGraphLaunch(self.graphs["decode"], self.stream))

    def signal(self, ev, src, dst):
        check(self.cu.cuEventRecord(self.events[ev], src))
        check(self.cu.cuStreamWaitEvent(dst, self.events[ev], 0))

    def transfer(self, to, src, n):
        check(self.cu.cuMemcpyHtoDAsync_v2(P(to), P(src), N(n), self.copy))

    def record(self, ev, stream):
        check(self.cu.cuEventRecord(self.events[ev], stream))

    def cu_wait(self, ev, stream):
        check(self.cu.cuStreamWaitEvent(stream, self.events[ev], 0))
