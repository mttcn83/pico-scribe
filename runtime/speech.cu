// Matrix products use BF16 inputs reconstructed from the tuned model.
// Accumulators, residuals, adapters and beam scores stay in float32.
typedef unsigned short W;
__device__ __forceinline__ float loadw(W v) {
  return __uint_as_float((unsigned)v << 16);
}
__device__ __forceinline__ W savew(float v) {
  W y;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(y) : "f"(v));
  return y;
}
__device__ __forceinline__ float warpadd(float a) {
  for (int k = 16; k > 0; k >>= 1)
    a += __shfl_xor_sync(0xffffffffu, a, k);
  return a;
}
__device__ __forceinline__ float warpmaxval(float a) {
  for (int k = 16; k > 0; k >>= 1)
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, k));
  return a;
}
__device__ __forceinline__ float reduce(float v) {
  __shared__ float parts[32];
  int i = threadIdx.x;
  v = warpadd(v);
  if (!(i & 31))
    parts[i >> 5] = v;
  __syncthreads();
  return warpadd((i & 31) < (blockDim.x >> 5) ? parts[i & 31] : 0.f);
}
__device__ __forceinline__ float sigmoid(float x) {
  return 1.f / (1.f + __expf(-x));
}
#define KERNEL extern "C" __global__ void
#define ITEM int i = blockIdx.x * blockDim.x + threadIdx.x
KERNEL subsample(const W *x, W *out, const W *weight, const W *bias, int rows,
                 int cols, int first) {
  int ch = threadIdx.x;
  int t = blockIdx.x / (cols / 2), c = blockIdx.x % (cols / 2);
  float z = loadw(bias[ch]);
  for (int h = 0; h < 3; h++)
    for (int w = 0; w < 3; w++) {
      int a = 2 * t + h - 1, b = 2 * c + w - 1;
      if (a >= 0 && a < rows && b >= 0 && b < cols) {
        int idx = a * cols + b;
        z += loadw(x[first ? idx : idx * 256 + ch]) *
             loadw(weight[ch * 9 + h * 3 + w]);
      }
    }
  out[blockIdx.x * 256 + ch] = savew(first ? z * sigmoid(z) : z);
}
KERNEL front_bias(const W *x, W *y, const W *bias, int last) {
  int ch = threadIdx.x, t = blockIdx.x;
  float z = loadw(x[t * 256 + ch]) + loadw(bias[ch]);
  int j = last ? (t / 16) * 4096 + ch * 16 + t % 16 : t * 256 + ch;
  y[j] = savew(z * sigmoid(z));
}
KERNEL addbias(float *x, const W *b, int n, int d) {
  ITEM;
  if (i < n)
    x[i] += loadw(b[i % d]);
}
KERNEL castw(const float *x, W *y, int n) {
  ITEM;
  if (i < n)
    y[i] = savew(x[i]);
}
KERNEL normw(const float *x, W *dst, const W *w, int d) {
  int j = blockIdx.x * d;
  float s = 0.f;
  for (int i = threadIdx.x; i < d; i += blockDim.x)
    s += x[j + i] * x[j + i];
  float a = rsqrtf(reduce(s) / d + 2.44140625e-10f);
  for (int i = threadIdx.x; i < d; i += blockDim.x)
    dst[j + i] = savew(x[j + i] * a * loadw(w[i]));
}
// One 256-thread block per decoder row. Keep normw's exact FP32 summation
// order and use one set of registers for both the residual and the next norm.
KERNEL decoder_residual_norm(float *x, const float *y, W *dst, const W *w) {
  constexpr int d = 1024;
  int base = blockIdx.x * d + threadIdx.x;
  float v[4], s = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    int j = base + 256 * k;
    v[k] = x[j] + (y[j] + 0.f);
    x[j] = v[k];
    s += v[k] * v[k];
  }
  float a = rsqrtf(reduce(s) / d + 2.44140625e-10f);
#pragma unroll
  for (int k = 0; k < 4; ++k)
    dst[base + 256 * k] = savew(v[k] * a * loadw(w[threadIdx.x + 256 * k]));
}
KERNEL residual(float *x, const float *y, const W *bias, int n, int d,
                float scale) {
  ITEM;
  if (i < n)
    x[i] += scale * (y[i] + (bias ? loadw(bias[i % d]) : 0.f));
}
KERNEL gated(const float *a, const float *b, W *z, const W *ba, const W *bb,
             int n, int d) {
  ITEM;
  if (i < n) {
    float u = a[i], v = b[i];
    if (ba) {
      u += loadw(ba[i % d]);
      v += loadw(bb[i % d]);
    }
    z[i] = savew((u * sigmoid(u)) * v);
  }
}
KERNEL glu(const float *a, float *z, const W *bias, int n, const int *length) {
  ITEM;
  if (i < n) {
    int c = i % 768, t = i / 768;
    float u = a[1536 * t + c] + loadw(bias[c]);
    float v = a[1536 * t + 768 + c] + loadw(bias[c + 768]);
    z[i] = t < *length ? u * sigmoid(v) : 0;
  }
}
KERNEL depth(const float *a, W *y, const W *w, const W *b, const W *mean,
             const W *var, const W *scale, const W *shift, int rows) {
  ITEM;
  if (i >= rows * 768)
    return;
  int c = i % 768, t = i / 768;
  float u = loadw(b[c]);
#pragma unroll
  for (int j = -4; j <= 4; j++)
    if (t + j >= 0 && t + j < rows)
      u += a[i + j * 768] * loadw(w[c * 9 + j + 4]);
  u = (u - loadw(mean[c])) * rsqrtf(loadw(var[c]) + 1e-5f) * loadw(scale[c]) +
      loadw(shift[c]);
  y[i] = savew(u * sigmoid(u));
}
KERNEL adapt_down(const W *x, const float *a, float *z, int in) {
  int r = blockIdx.x / 16, c = blockIdx.x % 16;
  float t = 0;
  for (int i = threadIdx.x; i < in; i += blockDim.x)
    t += loadw(x[r * in + i]) * a[c * in + i];
  float u = reduce(t);
  if (!threadIdx.x)
    z[blockIdx.x] = u;
}
KERNEL adapt_up(float *x, const float *b, const float *z, int out, int n) {
  ITEM;
  if (i >= n)
    return;
  float v = 0;
#pragma unroll
  for (int j = 0; j < 16; j++)
    v += z[(i / out) * 16 + j] * b[(i % out) * 16 + j];
  x[i] += 2.f * v;
}
// Normalize each attention head and apply rotary position encoding when
// requested.
KERNEL headnorm(float *data, const W *w, int dim, int heads, const int *state,
                int rotary) {
  int lane = threadIdx.x & 31,
      row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int j = row * dim;
  float sum = 0.f;
  for (int c = lane; c < dim; c += 32)
    sum += data[j + c] * data[j + c];
  float inv = rsqrtf(warpadd(sum) / dim + 2.44140625e-10f);
  if (!rotary) {
    for (int c = lane; c < dim; c += 32)
      data[j + c] *= inv * loadw(w[c]);
    return;
  }
  int position = state ? state[0] : row / heads;
  for (int c = lane; c < dim / 2; c += 32) {
    int h = c + dim / 2;
    float u = data[j + c] * inv * loadw(w[c]),
          v = data[j + h] * inv * loadw(w[h]);
    float co, si;
    __sincosf(position * __expf(-9.210340372f * 2 * c / dim), &si, &co);
    data[j + c] = co * u - si * v;
    data[j + h] = si * u + co * v;
  }
}
KERNEL embedding(const signed char *w, float *out, const int *state, int prompt,
                 const float *scale) {
  ITEM;
  int ids[6] = {13764, 7, 4, 5, 221, 62};
  int id = prompt ? ids[i / 1024] : state[16 + i / 1024];
  out[i] = scale[id] * float(w[id * 1024 + (i % 1024)]);
}
KERNEL kvstore(float *keys, float *values, const float *k, const float *v,
               const int *state, int prompt) {
  ITEM;
  int b = i / 512;
  int off = prompt ? b * BEAMS * 512 : state[0] * BEAMS * 512 + b * 512;
  keys[off + i % 512] = k[i];
  values[off + i % 512] = v[i];
}
// One block per query and head. Encoder, text self-attention and
// cross-attention share the reduction. Beam history is an index path, never a
// copied KV bank.
KERNEL attend(const float *q, const float *k, const float *v, W *dst, int dim,
              const int *length, const int *state, int self, int prompt) {
  __shared__ float attw[512], maxima[4];
  int row = blockIdx.x / 8, h = blockIdx.x % 8;
  int query = blockIdx.x * dim;
  int count = self ? (prompt ? row + 1 : state[0] + 1) : *length;
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int start = self ? (h / 2) * 128 : h * dim;
  int stride = self ? 512 : dim * 8;
  const int *line = state + 16 + 4 * BEAMS + row * 512;
  float top = -1e30f;
  for (int t = warp; t < count; t += 4) {
    int kk = t;
    if (self)
      kk = t * BEAMS + (prompt ? 0 : (t == count - 1 ? row : line[t]));
    float val = 0;
    for (int c = lane; c < dim; c += 32)
      val += q[query + c] * k[kk * stride + start + c];
    float score = warpadd(val) * rsqrtf((float)dim);
    if (!lane)
      attw[t] = score;
    top = fmaxf(top, score);
  }
  if (!lane)
    maxima[warp] = top;
  __syncthreads();
  top = warpmaxval(lane < 4 ? maxima[lane] : -1e30f);
  float sum = 0.f;
  for (int t = tid; t < count; t += 128)
    sum += (attw[t] = __expf(attw[t] - top));
  float inv = 1.f / reduce(sum);
  if (tid < dim) {
    float o = 0.f;
    for (int t = 0; t < count; t++) {
      int kk = t;
      if (self)
        kk = t * BEAMS + (prompt ? 0 : (t == count - 1 ? row : line[t]));
      o += attw[t] * v[kk * stride + start + tid];
    }
    dst[query + tid] = savew(o * inv);
  }
}
