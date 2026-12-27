// BF16 X * transpose(W), FP32 accumulation. 64 x 64 output per CTA.
// Grid (out / 64, ceil(rows / 64)), 128 threads. K is a multiple of 32 and at
// least 64.
namespace nano_large {
__device__ __forceinline__ void dot(float4 &v, uint4 a, uint4 c, uint4 b) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(v.x), "+f"(v.y), "+f"(v.z), "+f"(v.w)
      : "r"(a.x), "r"(c.x), "r"(a.y), "r"(c.y), "r"(b.x), "r"(b.y));
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(v.x), "+f"(v.y), "+f"(v.z), "+f"(v.w)
      : "r"(a.z), "r"(c.z), "r"(a.w), "r"(c.w), "r"(b.z), "r"(b.w));
}
__device__ __forceinline__ void write(void *dst, int i, float a, float b,
                                      int halfOut) {
  if (halfOut)
    reinterpret_cast<unsigned *>(dst)[i / 2] =
        unsigned(savew(a)) | (unsigned(savew(b)) << 16);
  else
    reinterpret_cast<float2 *>(dst)[i / 2] = make_float2(a, b);
}
__device__ __forceinline__ void issue(uint4 *sx, uint4 *sw, const W *w,
                                      const W *x, int in, int rows, int k,
                                      int x0, int w0) {
  int t = threadIdx.x;
#pragma unroll
  for (int j = 0; j < 2; j++) {
    int r = j * 32 + (t >> 2), c = k + (t & 3) * 8;
    const W *addr = w + (w0 + r) * in + c;
    const W *input = x + (x0 + r < rows ? x0 + r : 0) * in + c;
    unsigned wd = __cvta_generic_to_shared(sw + t + j * 128);
    unsigned xd = __cvta_generic_to_shared(sx + t + j * 128);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(wd),
                 "l"(addr)
                 : "memory");
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(xd),
                 "l"(input), "r"(x0 + r < rows ? 16 : 0)
                 : "memory");
  }
}
} // namespace nano_large

extern "C" __global__ void gemm(const W *__restrict__ w,
                                const W *__restrict__ x, void *__restrict__ dst,
                                int rows, int in, int out, int halfOut) {
  const int t = threadIdx.x, lane = t & 31;
  const int x0 = blockIdx.y * 64, w0 = blockIdx.x * 64;
  const int xr = (t >> 6) * 32, wr = ((t >> 5) & 1) * 32;
  __shared__ uint4 tileX[2][256], tileW[2][256];
  float4 z[2][4] = {};
#pragma unroll
  for (int j = 0; j < 2; j++) {
    nano_large::issue(tileX[j], tileW[j], w, x, in, rows, 32 * j, x0, w0);
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
#pragma unroll 1
  for (int k = 0; k < in; k += 32) {
    int stage = (k >> 5) & 1;
    uint4 *sx = tileX[stage], *sw = tileW[stage];
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncthreads();
    // The same K permutation on both operands lets each lane load
    // contiguous eight-element fragments instead of four scattered pairs.
    uint4 u[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      u[j] = sx[4 * xr + lane + j * 32];
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      uint4 v = sw[4 * wr + lane + n * 32];
#pragma unroll
      for (int m = 0; m < 2; ++m)
        nano_large::dot(z[m][n], u[2 * m], u[2 * m + 1], v);
    }
    __syncthreads();
    if (k + 64 < in)
      nano_large::issue(sx, sw, w, x, in, rows, k + 64, x0, w0);
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
#pragma unroll
  for (int m = 0; m < 2; ++m) {
    int r = x0 + xr + m * 16 + (lane >> 2);
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      int i = r * out + w0 + wr + n * 8 + (lane & 3) * 2;
      float4 v = z[m][n];
      if (r < rows)
        nano_large::write(dst, i, v.x, v.y, halfOut);
      if (r + 8 < rows)
        nano_large::write(dst, i + out * 8, v.z, v.w, halfOut);
    }
  }
}
