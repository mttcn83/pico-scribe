template <int bits>
__device__ __forceinline__ void expand(const unsigned char *data,
                                       const W *scales, W *dst, int group) {
  int lane = threadIdx.x % 32,
      warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  data += warp * bits * 32 + lane;
  unsigned vals[bits];
#pragma unroll
  for (int i = 0; i < bits; ++i)
    vals[i] = data[i * 32];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    int i = j * bits / 8, r = (j * bits) % 8;
    unsigned u = vals[i] >> r;
    if (r + bits > 8)
      u |= vals[i + 1] << (8 - r);
    int k = warp * 256 + j * 32 + lane;
    // Each deployed 4/5-bit scale is shared by exactly one warp.
    int scale = bits == 6 ? k / group : warp * 8 + j;
    W h = scales[scale];
    float s;
    asm("cvt.f32.f16 %0, %1;" : "=f"(s) : "h"(h));
    dst[k] = savew(s * (int(u & ((1 << bits) - 1)) - (1 << (bits - 1))));
  }
}
KERNEL expand6(const unsigned char *src, const W *scale, W *dst, int group) {
  expand<6>(src, scale, dst, group);
}

KERNEL expand5(const unsigned char *src, const W *scale, W *dst, int group) {
  expand<5>(src, scale, dst, group);
}

KERNEL expand4(const unsigned char *src, const W *scale, W *dst, int group) {
  expand<4>(src, scale, dst, group);
}
