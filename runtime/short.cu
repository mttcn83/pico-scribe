// One CTA owns 16 output features. All workers see the same permutation of
// the reduction dimension, so loads span complete sectors without a separate
// weight transform. Launch as <<<out / 16, 256>>>. Input is 1..8 BF16 rows.
namespace nano_short {
__device__ __forceinline__ void mma(float4 &z, unsigned a, unsigned b,
                                     unsigned c, unsigned d, unsigned x,
                                     unsigned y) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(z.x), "+f"(z.y), "+f"(z.z), "+f"(z.w)
      : "r"(a), "r"(b), "r"(c), "r"(d), "r"(x), "r"(y));
}

// Each lane receives two signed bytes. The low seven bits form a
// BF16 integer in [128,255]. Subtract 128 or 256 using the sign bit.
// Every intermediate and each signed result are exactly representable.
__device__ __forceinline__ unsigned pair(unsigned p) {
  unsigned lanes = __byte_perm(p, 0x43434343u, 0x4140);
  unsigned value = lanes & 0x437f437fu;
  unsigned bias = (lanes & 0x00800080u) | 0x43004300u;
  unsigned out;
  asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(value), "r"(bias));
  return out;
}

template <bool quant>
__device__ __forceinline__ void product(const void *w, const W *x, float *dst,
                                         int rows, int in, int out,
                                         const float *scale, int tile = blockIdx.x) {
  constexpr int warps = 8;
  const int tid = threadIdx.x, lane = tid & 31;
  const int row = lane >> 2, col = (lane & 3) * 2;
  const int f = tile * 16 + row;
  const int k0 = (tid >> 5) * 32 + (lane & 3) * 8;
  const W *input = x + (row < rows ? row : 0) * in;
  float4 z = {0, 0, 0, 0};
#pragma unroll 4
  for (int k = k0; k < in; k += warps * 32) {
    uint4 v = *reinterpret_cast<const uint4 *>(input + k);
    if (quant) {
      const signed char *a = static_cast<const signed char *>(w) + f * in + k;
      uint2 u = *reinterpret_cast<const uint2 *>(a);
      uint2 t = *reinterpret_cast<const uint2 *>(a + 8 * in);
      mma(z, pair(u.x), pair(t.x), pair(u.x >> 16), pair(t.x >> 16), v.x, v.y);
      mma(z, pair(u.y), pair(t.y), pair(u.y >> 16), pair(t.y >> 16), v.z, v.w);
    } else {
      const W *a = static_cast<const W *>(w) + f * in + k;
      uint4 u = *reinterpret_cast<const uint4 *>(a);
      uint4 t = *reinterpret_cast<const uint4 *>(a + 8 * in);
      mma(z, u.x, t.x, u.y, t.y, v.x, v.y);
      mma(z, u.z, t.z, u.w, t.w, v.z, v.w);
    }
  }
  __shared__ float4 partial[warps * 32];
  partial[tid] = z;
  __syncthreads();
  if (tid >= 32 || col >= rows)
    return;
#pragma unroll
  for (int i = 1; i < warps; ++i) {
    float4 a = partial[i * 32 + lane];
    z.x += a.x;
    z.y += a.y;
    z.z += a.z;
    z.w += a.w;
  }
  float lo = quant ? scale[f] : 1.f, hi = quant ? scale[f + 8] : 1.f;
  dst[col * out + f] = z.x * lo;
  dst[col * out + f + 8] = z.z * hi;
  if (col + 1 < rows) {
    dst[(col + 1) * out + f] = z.y * lo;
    dst[(col + 1) * out + f + 8] = z.w * hi;
  }
}
} // namespace nano_short

extern "C" __global__ void shortgemm(const W *weight, const W *x, float *dst,
                                     int rows, int in, int out) {
  nano_short::product<false>(weight, x, dst, rows, in, out, nullptr);
}
extern "C" __global__ void shortq(const signed char *weight, const W *x,
                                  float *dst, int rows, int in, int out,
                                  const float *scale) {
  nano_short::product<true>(weight, x, dst, rows, in, out, scale);
}

// Q,K,V and MLP projections share an input. Launch their independent tiles
// together so a short single-utterance decoder can occupy more SMs.
KERNEL qkv_short(const W* x, int rows,
                 const signed char *qw,const float *qs,float *q,
                 const signed char *kw,const float *ks,float *k,
                 const signed char *vw,const float *vs,float *v) {
  const int t = blockIdx.x;
  const bool first=t<64, last=t>=96;
  nano_short::product<true>(first?qw:last?vw:kw,x,first?q:last?v:k,
     rows,1024,first?1024:512,first?qs:last?vs:ks,first?t:last?t-96:t-64);
}
KERNEL gate_short(const W* x,int rows,
                  const signed char *aw,const float *as,float *a,
                  const signed char *bw,const float *bs,float *b) {
  const int t = blockIdx.x;
  const bool second=t>=192;
  nano_short::product<true>(second?bw:aw,x,second?b:a,rows,1024,3072,
     second?bs:as,second?t-192:t);
}
// The projection groups use disjoint 16-wide slices of existing scratch.
KERNEL qkv_down(const W *x,const float *aq,const float *ak,const float *av,float *z) {
  int row=blockIdx.x/16,col=blockIdx.x%16,proj=blockIdx.y;
  const float* a=proj==0?aq:(proj==1?ak:av);
  float t=0.f;
  #pragma unroll
  for (int i=threadIdx.x;i<1024;i+=128)
    t+=loadw(x[row*1024+i])*a[col*1024+i];
  float u=reduce(t);
  if(!threadIdx.x) z[proj*128+blockIdx.x]=u;
}
KERNEL qkv_up(const float *z,int rows,float *q,const float *bq,
              float *k,const float *bk,float *v,const float *bv) {
  int tid=blockIdx.x*blockDim.x+threadIdx.x;
  int proj=tid<rows*1024?0:(tid<rows*1536?1:2);
  const float *b=proj==0?bq:(proj==1?bk:bv);
  float *x=proj==0?q:(proj==1?k:v);
  int width=proj==0?1024:512;
  int idx=tid-(proj==0?0:rows*(proj==1?1024:1536));
  float t=0.f;
  #pragma unroll
  for (int i=0;i<16;++i)
    t+=z[proj*128+idx/width*16+i]*b[idx%width*16+i];
  x[idx]+=2.f*t;
}
