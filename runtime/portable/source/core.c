#include <math.h>
#include <stdint.h>
#include <string.h>
#include <wasm_simd128.h>
typedef uint16_t W;
#include "weights.h"
#define EX(name) __attribute__((export_name(#name)))
#define T 202
#define S 256000
#define D 768
// Keep up to four adjacent segments while each encoder block is resident.
static float segments[4][T * D], *x = segments[0];
static int lengths[4];
#define M 320
#define H 1024

// All four segments retain their own x. Other workspaces are used serially.
// Preparing a segment consumes audio and features before encoder expansion.
// Each attention step finishes before either feed-forward projection starts.
static float y[T * D], a[T * 2304], b[T * 2304];
static float *const audio = a, *const features = a + S;
static float *const q = a, *const k = a + T * D, *const v = a + 2 * T * D;
static float *const att = b;
// begin() finishes building the cross-attention caches before decode() runs.
// The decoder computes logits last, after its hidden states are complete.
static float *const proj = b, *const all_logits = a;
_Static_assert(S + 1601 * 128 <= T * 2304, "front-end workspace");
_Static_assert(3 * D <= 2304 && H <= 2304, "encoder workspace");
_Static_assert(6 * H <= T * D && 4 * 16384 <= T * 2304, "decoder workspace");

// Subsampling finishes before the first decoder token. Their workspaces
// never overlap in time, including when a new recording is opened.
typedef struct {
  int ancestry[M];
  int ids[M];
  float score;
} Beam;
static union {
  unsigned char bank[BANK_BYTES] __attribute__((aligned(16)));
  struct {
    float img[136 * 64 * 256], tmp[68 * 32 * 256];
    unsigned char weights[FRONT_BYTES] __attribute__((aligned(16)));
  } conv;
  struct {
    float keys[4][T * H], values[4][T * H];
    union {
      // begin() consumes every BF16 projection before initializing beams.
      unsigned char weights[CROSS_BYTES] __attribute__((aligned(16)));
      struct {
        // Time-major history is immutable. A branch copies just its ancestry.
        float history_k[4][M * 4 * 512], history_v[4][M * 4 * 512];
        Beam beam[2][4];
      };
    };
  } dec;
} scratch;
_Static_assert(sizeof(scratch) == BANK_BYTES, "workspace exceeds the layer bank");
// The front end is released after preparation. Keep only its final norm.
static W saved_norm[D];
#define front scratch.conv.weights
#define cross_weights scratch.dec.weights
#define layer scratch.bank
#define image scratch.conv.img
#define small scratch.conv.tmp
#define ck scratch.dec.keys
#define cv scratch.dec.values
#define beams scratch.dec.beam
static int n;
EX(wave) float *wave(void) { return audio; }
EX(bank) unsigned char *bank(void) { return layer; }
EX(front_ptr) unsigned char *front_ptr(void) { return front; }
EX(decoder_ptr) unsigned char *decoder_ptr(void) { return decoder; }
EX(decoder_bytes) int decoder_bytes(void) { return sizeof(decoder); }
EX(cross_ptr) unsigned char *cross_ptr(void) { return cross_weights; }
EX(expand_ptr) unsigned char *expand_ptr(void) {
  // Park the packed block at the far end of its own expansion workspace.
  return bank() + (BANK_BYTES - PACKED_BYTES);
}
static inline float f(W x) {
  union {
    uint32_t u;
    float f;
  } z = {.u = (uint32_t)x << 16};
  return z.f;
}
static inline float sig(float x) { return 1 / (1 + expf(-x)); }
static inline float silu(float x) { return x * sig(x); }
static inline float sum(v128_t x) {
  return (wasm_f32x4_extract_lane(x, 0) + wasm_f32x4_extract_lane(x, 2)) +
         (wasm_f32x4_extract_lane(x, 1) + wasm_f32x4_extract_lane(x, 3));
}
static inline float dot(const float *a, const float *b, int size) {
  v128_t s = wasm_f32x4_splat(0);
  for (int i = 0; i < size; i += 4)
    s = wasm_f32x4_add(
        s, wasm_f32x4_mul(wasm_v128_load(a + i), wasm_v128_load(b + i)));
  return sum(s);
}
// Compute two output channels and up to five frames together. Reusing each
// input vector across both channels cuts activation loads in half.
static inline v128_t mac(v128_t w, v128_t u, v128_t acc) {
#ifdef __wasm_relaxed_simd__
  return wasm_f32x4_relaxed_madd(w, u, acc);
#else
  return wasm_f32x4_add(acc, wasm_f32x4_mul(w, u));
#endif
}
static inline v128_t unpack4(const W *src) {
  v128_t w = wasm_v128_load64_zero(src);
  return wasm_i16x8_shuffle(wasm_i32x4_splat(0), w, 0, 8, 1, 9, 2, 10, 3, 11);
}

// Compile a fixed-size kernel for each tail length as well as the main
// five-frame tile. Each channel keeps the original four-lane FMA sequence.
static inline __attribute__((always_inline)) void
project_pair(int count, int in, int out, const float *src, float *dst,
             const W *w, float base0, float base1) {
  v128_t a[5] = {0}, b[5] = {0};
  for (int h = 0; h < in; h += 4) {
    v128_t lo = unpack4(w + h), hi = unpack4(w + in + h);
#pragma clang loop unroll(full)
    for (int r = 0; r < count; r++) {
      v128_t u = wasm_v128_load(src + r * in + h);
      a[r] = mac(lo, u, a[r]);
      b[r] = mac(hi, u, b[r]);
    }
  }
#pragma clang loop unroll(full)
  for (int r = 0; r < count; r++) {
    dst[r * out] = base0 + sum(a[r]);
    dst[r * out + 1] = base1 + sum(b[r]);
  }
}
#ifdef __wasm_simd128__
// In this range, adding 1.5 * 2^23 rounds to an integer. The low half of
// each FP32 bit pattern holds its signed two's-complement representation.
static inline v128_t round_i16x8(v128_t lo, v128_t hi, v128_t scale) {
  v128_t off = wasm_f32x4_splat(12582912.0f);
  v128_t a = mac(lo, scale, off), b = mac(hi, scale, off);
  return wasm_i16x8_shuffle(a, b, 0, 2, 4, 6, 8, 10, 12, 14);
}
static inline float peak4(v128_t v) {
  float a = fmaxf(wasm_f32x4_extract_lane(v, 0), wasm_f32x4_extract_lane(v, 1));
  float b = fmaxf(wasm_f32x4_extract_lane(v, 2), wasm_f32x4_extract_lane(v, 3));
  return fmaxf(fmaxf(a, b), 1e-16f);
}
static inline float scale_row(const float *src, W *dst, int in, float range) {
  v128_t z = wasm_i32x4_splat(0);
  for (int i = 0; i < in; i += 4)
    z = wasm_u32x4_max(z, wasm_f32x4_abs(wasm_v128_load(src + i)));
  float scale = peak4(z) / range;
  v128_t sc = wasm_f32x4_splat(1.f / scale);
  for (int i = 0; i < in; i += 8)
    wasm_v128_store(dst + i, round_i16x8(wasm_v128_load(src + i),
                                         wasm_v128_load(src + i + 4), sc));
  return scale;
}
static inline float scale_kernel(const W *src, W *dst, int in, float range) {
  v128_t z = wasm_i32x4_splat(0), peak = z;
  for (int i = 0; i < in; i += 8)
    peak = wasm_u16x8_max(
        peak, wasm_v128_and(wasm_v128_load(src + i), wasm_i16x8_splat(0x7fff)));
  float scale =
      peak4(wasm_i16x8_shuffle(
          z, wasm_u16x8_max(peak, wasm_i32x4_shuffle(peak, peak, 2, 3, 0, 1)),
          0, 8, 1, 9, 2, 10, 3, 11)) /
      range;
  v128_t sc = wasm_f32x4_splat(1.f / scale);
  for (int i = 0; i < in; i += 8)
    wasm_v128_store(dst + i,
                    round_i16x8(unpack4(src + i), unpack4(src + i + 4), sc));
  return scale;
}
static __attribute__((noinline)) void project_i16(int rows, int in, int out,
                                                  float *src, float *dst,
                                                  W *weights, W *bias) {
  float scale[T];
  W packed[T * 2304], kernel[2 * 2304];
  // Dot products have four independent signed accumulators. The two
  // worst cases are 192 * 3300^2 and 576 * 1900^2, both below INT32_MAX.
  // The largest tile lives on the existing 1 MiB bounded WASM stack.
  _Static_assert(
      T * 2304 * sizeof(W) + 2 * 2304 * sizeof(W) + T * sizeof(float) < 950000,
      "projection stack");
  float range = in == 768 ? 3300.f : 1900.f;
  for (int r = 0; r < rows; r++)
    scale[r] = scale_row(src + r * in, packed + r * in, in, range);
  for (int j = 0; j < out; j += 2) {
    float s0 = scale_kernel(weights + j * in, kernel, in, range);
    float s1 = scale_kernel(weights + (j + 1) * in, kernel + in, in, range);
    float b0 = bias ? f(bias[j]) : 0, b1 = bias ? f(bias[j + 1]) : 0;
    int i = 0;
    for (; i + 4 <= rows; i += 4) {
      v128_t a[4] = {0}, b[4] = {0};
#pragma clang loop unroll(disable)
      for (int h = 0; h < in; h += 8) {
        v128_t p = wasm_v128_load(kernel + h),
               q = wasm_v128_load(kernel + in + h);
#pragma clang loop unroll(full)
        for (int t = 0; t < 4; t++) {
          v128_t u = wasm_v128_load(packed + (i + t) * in + h);
          a[t] = wasm_i32x4_add(a[t], wasm_i32x4_dot_i16x8(u, p));
          b[t] = wasm_i32x4_add(b[t], wasm_i32x4_dot_i16x8(u, q));
        }
      }
#pragma clang loop unroll(full)
      for (int t = 0; t < 4; t++) {
        dst[(i + t) * out + j] =
            b0 + scale[i + t] * s0 * sum(wasm_f32x4_convert_i32x4(a[t]));
        dst[(i + t) * out + j + 1] =
            b1 + scale[i + t] * s1 * sum(wasm_f32x4_convert_i32x4(b[t]));
      }
    }
    for (; i < rows; i++) {
      v128_t a = wasm_i32x4_splat(0), b = wasm_i32x4_splat(0);
      for (int h = 0; h < in; h += 8) {
        v128_t u = wasm_v128_load(packed + i * in + h);
        a = wasm_i32x4_add(a,
                           wasm_i32x4_dot_i16x8(u, wasm_v128_load(kernel + h)));
        b = wasm_i32x4_add(
            b, wasm_i32x4_dot_i16x8(u, wasm_v128_load(kernel + in + h)));
      }
      dst[i * out + j] = b0 + scale[i] * s0 * sum(wasm_f32x4_convert_i32x4(a));
      dst[i * out + j + 1] =
          b1 + scale[i] * s1 * sum(wasm_f32x4_convert_i32x4(b));
    }
  }
}
#endif

static void linear(int rows, int in, int out, float *src, float *dst,
                   W *weights, W *bias) {
#ifdef __wasm_simd128__
  if ((in == 768 || in == 2304) && rows >= 30 && rows <= T) {
    project_i16(rows, in, out, src, dst, weights, bias);
    return;
  }
#endif
  for (int start = 0; start < rows; start += 10) {
    int end = start + 10 < rows ? start + 10 : rows;
    for (int j = 0; j < out; j += 2) {
      W *w = weights + j * in;
      float base0 = bias ? f(bias[j]) : 0, base1 = bias ? f(bias[j + 1]) : 0;
      int i = start;
#define PROJECT(t)                                                             \
  project_pair(t, in, out, src + i * in, dst + i * out + j, w, base0, base1)
      for (; i + 5 <= end; i += 5)
        PROJECT(5);
      switch (end - i) {
      case 4:
        PROJECT(4);
        break;
      case 3:
        PROJECT(3);
        break;
      case 2:
        PROJECT(2);
        break;
      case 1:
        PROJECT(1);
        break;
      }
#undef PROJECT
    }
  }
}

// Process a pair of output channels for the whole beam at once. Each
// signed byte is converted once, and its channel scale is applied only to
// the final dot product. Activations and accumulators stay in float32.
static inline __attribute__((always_inline)) void
qkernel(int rows, int in, int out, const float *src, float *dst,
        const int8_t *weights, const float *scale) {
  for (int j = 0; j < out; j += 2) {
    const int8_t *w = weights + j * in;
    v128_t s[6] = {0}, t[6] = {0};
    // Every quantized projection has a multiple of 16 input features.
    // Unroll adjacent groups without changing their accumulation order.
#pragma clang loop unroll_count(2)
    for (int h = 0; h < in; h += 8) {
      v128_t w0 = wasm_i16x8_load8x8(w + h);
      v128_t w1 = wasm_i16x8_load8x8(w + h + in);
      v128_t lo0 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(w0));
      v128_t lo1 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(w1));
#pragma clang loop unroll(full)
      for (int r = 0; r < rows; ++r) {
        v128_t u = wasm_v128_load(src + r * in + h);
        s[r] = mac(lo0, u, s[r]);
        t[r] = mac(lo1, u, t[r]);
      }
      v128_t hi0 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(w0));
      v128_t hi1 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(w1));
#pragma clang loop unroll(full)
      for (int r = 0; r < rows; ++r) {
        v128_t u = wasm_v128_load(src + r * in + h + 4);
        s[r] = mac(hi0, u, s[r]);
        t[r] = mac(hi1, u, t[r]);
      }
    }
#pragma clang loop unroll(full)
    for (int r = 0; r < rows; ++r) {
      dst[r * out + j] = scale[j] * sum(s[r]);
      dst[r * out + j + 1] = scale[j + 1] * sum(t[r]);
    }
  }
}

// In WebAssembly, quantize each beam's activations once per projection.
// SIMD dot products consume eight signed pairs at a time. Each int32 lane
// sums in/4 products. The widest matrix fits 768 * 16384 * 128 < 2^31.
// Use the area past the four logit rows in the existing decoder workspace.
#ifdef __wasm_simd128__
_Static_assert(4 * 16384 + 2 * 3072 <= T * 2304, "packed activation scratch");
static void four_beams(int in, int out, const float *src, float *dst,
                       const int8_t *weights, const float *scale) {
  unsigned char *packed = (unsigned char *)(a + 4 * 16384);
  float inverse[4];
  const float range = in == 1024 ? 32767.f : 16384.f;
  for (int r = 0; r < 4; r++) {
    const float *row = src + r * in;
    float peak = 1e-20f;
    for (int h = 0; h < in; h++)
      peak = fmaxf(peak, fabsf(row[h]));
    v128_t factor = wasm_f32x4_splat(range / peak);
    inverse[r] = peak / range;
    for (int h = 0; h < in; h += 8) {
      v128_t x = wasm_f32x4_mul(wasm_v128_load(row + h), factor);
      v128_t y = wasm_f32x4_mul(wasm_v128_load(row + h + 4), factor);
      v128_t lo = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(x));
      v128_t hi = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(y));
      wasm_v128_store(packed + h * 8 + r * 16, wasm_i16x8_narrow_i32x4(lo, hi));
    }
  }
  for (int j = 0; j < out; j += 2) {
    const int8_t *w = weights + j * in;
    v128_t s[4] = {0}, t[4] = {0};
#pragma clang loop unroll(disable)
    for (int h = 0; h < in; h += 8) {
      v128_t lo = wasm_i16x8_load8x8(w + h);
      v128_t hi = wasm_i16x8_load8x8(w + h + in);
#pragma clang loop unroll(full)
      for (int r = 0; r < 4; r++) {
        v128_t v = wasm_v128_load(packed + h * 8 + r * 16);
        s[r] = wasm_i32x4_add(s[r], wasm_i32x4_dot_i16x8(lo, v));
        t[r] = wasm_i32x4_add(t[r], wasm_i32x4_dot_i16x8(hi, v));
      }
    }
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      dst[r * out + j] = scale[j] * inverse[r] * sum(wasm_f32x4_convert_i32x4(s[r]));
      dst[r * out + j + 1] = scale[j + 1] * inverse[r] * sum(wasm_f32x4_convert_i32x4(t[r]));
    }
  }
}
#else
// In the steady four-beam loop, convert only the current group of four
// int8 weights per channel. This keeps fewer live SIMD values without
// changing any input, multiply-add, reduction or channel scale.
static inline v128_t four_weights(const int8_t *w) {
  v128_t bytes = wasm_v128_load32_zero(w);
  v128_t words = wasm_i16x8_extend_low_i8x16(bytes);
  return wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(words));
}
static inline __attribute__((always_inline)) void
four_beams(int in, int out, const float *src, float *dst,
           const int8_t *weights, const float *scale) {
  for (int j = 0; j < out; j += 2) {
    const int8_t *w = weights + j * in;
    v128_t s[4] = {0}, t[4] = {0};
#pragma clang loop unroll(disable)
    for (int h = 0; h < in; h += 4) {
      v128_t lo = four_weights(w + h);
      v128_t hi = four_weights(w + h + in);
#pragma clang loop unroll(full)
      for (int r = 0; r < 4; r++) {
        v128_t u = wasm_v128_load(src + r * in + h);
        s[r] = mac(lo, u, s[r]);
        t[r] = mac(hi, u, t[r]);
      }
    }
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
      dst[r * out + j] = scale[j] * sum(s[r]);
      dst[r * out + j + 1] = scale[j + 1] * sum(t[r]);
    }
  }
}
#endif

static void linearq(int rows, int in, int out, const float *src, float *dst,
                    const int8_t *weights, const float *scale) {
  if (rows == 4)
    four_beams(in, out, src, dst, weights, scale);
  else if (rows == 6)
    qkernel(6, in, out, src, dst, weights, scale);
  else if (rows == 1)
    qkernel(1, in, out, src, dst, weights, scale);
  else
    __builtin_trap();
}

static void norm(float *src, float *dst, int rows, int d, W *w) {
  for (int i = 0; i < rows; i++) {
    float inv = 1 / sqrtf(dot(src, src, d) / d + 2.44140625e-10f);
    for (int j = 0; j < d; j++)
      dst[j] = src[j] * inv * f(w[j]);
    src += d;
    dst += d;
  }
}
static void rotate(float *data, int heads, int dim, int pos) {
  for (int i = 0; i < dim / 2; i++) {
    float phase = pos / powf(10000, 2.f * i / dim), c = cosf(phase),
          s = sinf(phase);
    for (int j = 0; j < heads; j++) {
      float *p = data + j * dim + i;
      float x = p[0], y = p[dim / 2];
      p[0] = x * c - y * s;
      p[dim / 2] = x * s + y * c;
    }
  }
}
static void attention(float *query, float *keys, float *values, float *dst,
                      int count, int dim, int kv, const int *path) {
  for (int h = 0; h < 8; h++) {
    float scores[512], max = -1e30f, total = 0;
    int off = h / (8 / kv) * dim;
    for (int t = 0; t < count; t++) {
      float z = dot(query + h * dim,
                    keys + (path ? path[t] : t) * kv * dim + off, dim) /
                sqrtf(dim);
      scores[t] = z;
      if (z > max)
        max = z;
    }
    for (int t = 0; t < count; t++)
      total += (scores[t] = expf(scores[t] - max));
    float *out = dst + h * dim;
    memset(out, 0, dim * sizeof(float));
    for (int t = 0; t < count; t++) {
      float p = scores[t] / total;
      for (int j = 0; j < dim; j++)
        out[j] += p * values[(path ? path[t] : t) * kv * dim + off + j];
    }
  }
}
static void spectrogram(int samples) {
  static float win[400], re[512], im[512], power[257];
  for (int i = 0; i < 400; i++)
    win[i] = .5f - .5f * cosf(6.283185307f * i / 399);
  // The transform size and twiddle factors are identical for every frame.
  float cosines[512], sines[512];
  for (int size = 2; size <= 512; size *= 2)
    for (int j = 0; j < size / 2; j++) {
      int idx = size / 2 + j;
      float th = -6.283185307f * j / size;
      cosines[idx] = cosf(th);
      sines[idx] = sinf(th);
    }
  // Quiet waveforms need headroom above the fixed dither noise floor.
  // Speech detection has already run on the original signal.
  float peak = 0;
  for (int i = 0; i < samples; i++)
    peak = fmaxf(peak, fabsf(audio[i]));
  if (peak > 0 && peak < .05f) {
    float gain = fminf(100.f, .15f / peak);
    for (int i = 0; i < samples; i++)
      audio[i] *= gain;
  }
  unsigned seed = samples;
  for (int i = 0; i < samples; i++) {
    seed = 1664525u * seed + 1013904223u;
    audio[i] += ((seed >> 8) / 16777216.f - .5f) * 3.4641e-5f;
  }
  for (int i = samples - 1; i > 0; i--)
    audio[i] -= .97f * audio[i - 1];
  int frames = samples / 160;
  for (int t = 0; t < frames; t++) {
    memset(re, 0, sizeof(re));
    memset(im, 0, sizeof(im));
    for (int i = 0; i < 400; i++) {
      int idx = 160 * t + i - 200;
      if (idx >= 0 && idx < samples)
        re[56 + i] = audio[idx] * win[i];
    }
    for (int i = 1, j = 0; i < 512; i++) {
      int bit = 256;
      while (j & bit) {
        j ^= bit;
        bit >>= 1;
      }
      j |= bit;
      if (i < j) {
        float tmp = re[i];
        re[i] = re[j];
        re[j] = tmp;
      }
    }
    for (int size = 2; size <= 512; size *= 2)
      for (int j = 0; j < size / 2; j++) {
        float c = cosines[size / 2 + j], s = sines[size / 2 + j];
        for (int i = j; i < 512; i += size) {
          int h = i + size / 2;
          float r = re[h] * c - im[h] * s, u = re[h] * s + im[h] * c;
          re[h] = re[i] - r;
          im[h] = im[i] - u;
          re[i] += r;
          im[i] += u;
        }
      }
    for (int i = 0; i < 257; i++)
      power[i] = re[i] * re[i] + im[i] * im[i];
    for (int i = 0; i < 128; i++) {
      float energy = 0;
      for (int j = 0; j < 257; j++)
        energy += mel[i * 257 + j] * power[j];
      features[128 * t + i] = logf(energy + 5.9604645e-8f);
    }
  }
  for (int i = 0; i < 128; i++) {
    float m = 0, z = 0;
    for (int t = 0; t < frames; t++)
      m += features[t * 128 + i];
    m /= frames;
    for (int t = 0; t < frames; t++) {
      float d = features[t * 128 + i] - m;
      z += d * d;
    }
    z = sqrtf(z / (frames - 1)) + 1e-5f;
    for (int t = 0; t < frames; t++)
      features[t * 128 + i] = (features[t * 128 + i] - m) / z;
  }
}
static void conv(float *src, float *dst, int rows, int cols, int channels, W *w,
                 W *bias) {
  // The scalar convolution rounds multiplication before addition. Use
  // native vector arithmetic here so clang also honors this rule under
  // relaxed SIMD. The standard intrinsic wrappers can contract into FMA.
#pragma clang fp contract(off)
  typedef float Float4 __attribute__((vector_size(16)));
  // Read adjacent channels together for each of the nine taps.
  // Accumulate the taps in the same order as the scalar convolution.
  float taps[9][256], initial[256];
  for (int c = 0; c < 256; c++) {
    initial[c] = f(bias[c]);
    for (int h = 0; h < 9; h++)
      taps[h][c] = f(w[c * 9 + h]);
  }
  for (int t = 0; t < (rows + 1) / 2; t++)
    for (int i = 0; i < cols / 2; i++) {
      float *out = dst + (t * (cols / 2) + i) * 256;
      memcpy(out, initial, sizeof(initial));
      for (int h = -1; h <= 1; h++) {
        int r = t * 2 + h;
        if ((unsigned)r >= (unsigned)rows)
          continue;
        for (int j = -1; j <= 1; j++) {
          int s = i * 2 + j;
          if ((unsigned)s >= (unsigned)cols)
            continue;
          const float *tap = taps[(h + 1) * 3 + j + 1];
          const float *p = src + (r * cols + s) * channels;
          if (channels == 1) {
            v128_t u = wasm_f32x4_splat(*p);
            for (int c = 0; c < 256; c += 4) {
              Float4 z = (Float4)u * (Float4)wasm_v128_load(tap + c);
              wasm_v128_store(out + c,
                              (v128_t)((Float4)wasm_v128_load(out + c) + z));
            }
          } else {
            for (int c = 0; c < 256; c += 4) {
              Float4 z = (Float4)wasm_v128_load(p + c) *
                         (Float4)wasm_v128_load(tap + c);
              wasm_v128_store(out + c,
                              (v128_t)((Float4)wasm_v128_load(out + c) + z));
            }
          }
        }
      }
      if (channels == 1)
        for (int c = 0; c < 256; c++)
          out[c] = silu(out[c]);
    }
}
EX(start) int start(int samples) {
  if (samples < 480 || samples > S)
    return 0;
  memcpy(saved_norm, final_norm, sizeof(saved_norm));
  spectrogram(samples);
  int frames = samples / 160;
  // Three stride-two stages have a seven-frame radius. Supply eight
  // extra frames on both sides, preserving the global stride alignment.
  n = (frames + 7) / 8;
  for (int first = 0; first < n; first += 32) {
    int stop = first + 32 < n ? first + 32 : n;
    int left = first > 0;
    int base = (first - left) * 8;
    int limit = (stop + 1) * 8;
    int span = (frames < limit ? frames : limit) - base;
    conv(features + base * 128, image, span, 128, 1, pre_encode_conv_0,
         pre_encode_conv_0_bias);
    int r = (span + 1) / 2;
    conv(image, small, r, 64, 256, pre_encode_conv_2, pre_encode_conv_2_bias);
    r = (r + 1) / 2;
    linear(r * 32, 256, 256, small, image, pre_encode_conv_3,
           pre_encode_conv_3_bias);
    for (int j = 0; j < r * 32 * 256; j++)
      image[j] = silu(image[j]);
    conv(image, small, r, 32, 256, pre_encode_conv_5, pre_encode_conv_5_bias);
    int tile = (r + 1) / 2;
    linear(tile * 16, 256, 256, small, image, pre_encode_conv_6,
           pre_encode_conv_6_bias);
    for (int i = 0; i < tile; i++)
      for (int j = 0; j < 16; j++)
        for (int c = 0; c < 256; c++)
          small[i * 4096 + c * 16 + j] = silu(image[(i * 16 + j) * 256 + c]);
    linear(stop - first, 4096, D, small + left * 4096, x + first * D,
           pre_encode_out, pre_encode_out_bias);
  }
  return n;
}
EX(select_segment) void select_segment(int slot) {
  if ((unsigned)slot >= 4)
    __builtin_trap();
  x = segments[slot];
  n = lengths[slot];
}
EX(prepare) int prepare(int slot, int samples) {
  select_segment(slot);
  return lengths[slot] = start(samples);
}
#define FF(I)                                                                  \
  do {                                                                         \
    norm(x, y, n, D, e_norm_feed_forward##I);                                  \
    linear(n, D, 2304, y, a, e_feed_forward##I##_gate_proj,                    \
           e_feed_forward##I##_gate_proj_bias);                                \
    linear(n, D, 2304, y, b, e_feed_forward##I##_up_proj,                      \
           e_feed_forward##I##_up_proj_bias);                                  \
    for (int i = 0; i < n * 2304; i++)                                         \
      a[i] = silu(a[i]) * b[i];                                                \
    linear(n, 2304, D, a, y, e_feed_forward##I##_down_proj,                    \
           e_feed_forward##I##_down_proj_bias);                                \
    for (int i = 0; i < n * D; i++)                                            \
      x[i] += .5f * y[i];                                                      \
  } while (0)
#define E(t, z) linear(n, D, D, y, z, e_self_attn_linear_##t, 0)
EX(block) void block(int layer_id) {
  FF(1);
  norm(x, y, n, D, e_norm_self_att);
  E(q, q);
  E(k, k);
  E(v, v);
  norm(q, q, n * 8, 96, e_self_attn_q_norm);
  norm(k, k, n * 8, 96, e_self_attn_k_norm);
  for (int t = 0; t < n; t++) {
    rotate(q + t * D, 8, 96, t);
    rotate(k + t * D, 8, 96, t);
  }
  for (int t = 0; t < n; t++)
    attention(q + t * D, k, v, att + t * D, n, 96, 8, NULL);
  linear(n, D, D, att, y, e_self_attn_linear_out, e_self_attn_linear_out_bias);
  for (int i = 0; i < n * D; i++)
    x[i] += y[i];
  norm(x, y, n, D, e_norm_conv);
  linear(n, D, D * 2, y, a, e_conv_pointwise_conv1,
         e_conv_pointwise_conv1_bias);
  for (int t = 0; t < n; t++)
    for (int j = 0; j < D; j++)
      b[t * D + j] = a[t * D * 2 + j] * sig(a[t * D * 2 + D + j]);
  for (int t = 0; t < n; t++)
    for (int j = 0; j < D; j++) {
      float z = f(e_conv_depthwise_conv_bias[j]);
      for (int h = -4; h <= 4; h++)
        if (t + h >= 0 && t + h < n)
          z += f(e_conv_depthwise_conv[j * 9 + h + 4]) * b[(t + h) * D + j];
      z = (z - f(e_conv_batch_norm_running_mean[j])) /
          sqrtf(f(e_conv_batch_norm_running_var[j]) + 1e-5f);
      y[t * D + j] =
          silu(z * f(e_conv_batch_norm[j]) + f(e_conv_batch_norm_bias[j]));
    }
  linear(n, D, D, y, a, e_conv_pointwise_conv2, e_conv_pointwise_conv2_bias);
  for (int i = 0; i < n * D; i++)
    x[i] += a[i];
  FF(2);
}
#define DW(name) d_##name(idx)
#define QW(name) DW(name), d_##name##_scale(idx)
#define DL(name, out, src, dst) linearq(rows, H, out, src, dst, QW(name))

static float hidden[6 * H];
static void decode(Beam *beam, int pos, int active) {
  // All six known prompt tokens share one pass over the weights. Keep
  // their keys in adjacent slots and limit attention to the causal prefix.
  const int prompt = pos == 5;
  const int rows = prompt ? 6 : active;
  const int base = prompt ? 0 : pos * 4;
  for (int r = 0; r < rows; r++) {
    Beam *branch = beam + (prompt ? 0 : r);
    int step = prompt ? r : pos;
    branch->ancestry[step] = base + r;
    int token = branch->ids[step];
    const int8_t *embedding = d_embedding_token_embedding + token * H;
    float scale = d_embedding_token_embedding_scale[token];
    for (int j = 0; j < H; j++)
      hidden[r * H + j] = embedding[j] * scale;
  }
  for (int idx = 0; idx < 4; idx++) {
    float *key = scratch.dec.history_k[idx] + base * 512,
          *val = scratch.dec.history_v[idx] + base * 512;
    norm(hidden, y, rows, H, DW(self_norm));
    DL(self_attention_q_proj, H, y, q);
    DL(self_attention_k_proj, 512, y, key);
    DL(self_attention_v_proj, 512, y, val);
    norm(q, q, rows * 8, 128, DW(self_attention_q_norm));
    norm(key, key, rows * 4, 128, DW(self_attention_k_norm));
    for (int r = 0; r < rows; r++) {
      int step = prompt ? r : pos;
      rotate(q + r * H, 8, 128, step);
      rotate(key + r * 512, 4, 128, step);
      attention(q + r * H, scratch.dec.history_k[idx],
                scratch.dec.history_v[idx], att + r * H, step + 1, 128, 4,
                beam[prompt ? 0 : r].ancestry);
    }
    DL(self_attention_o_proj, H, att, y);
    for (int j = 0; j < rows * H; j++)
      hidden[j] += y[j];
    norm(hidden, y, rows, H, DW(cross_norm));
    DL(cross_attention_q_proj, H, y, q);
    norm(q, q, rows * 8, 128, DW(cross_attention_q_norm));
    for (int r = 0; r < rows; r++)
      attention(q + r * H, ck[idx], cv[idx], att + r * H, n, 128, 8, NULL);
    DL(cross_attention_o_proj, H, att, y);
    for (int j = 0; j < rows * H; j++)
      hidden[j] += y[j];
    norm(hidden, y, rows, H, DW(ffn_norm));
    linearq(rows, H, 3072, y, a, QW(ffn_gate_proj));
    linearq(rows, H, 3072, y, b, QW(ffn_up_proj));
    for (int j = 0; j < rows * 3072; j++)
      a[j] = silu(a[j]) * b[j];
    linearq(rows, 3072, H, a, y, QW(ffn_down_proj));
    for (int j = 0; j < rows * H; j++)
      hidden[j] += y[j];
  }
  norm(hidden + (prompt ? 5 * H : 0), y, active, H, d_final_norm);
  linearq(active, H, 16384, y, all_logits, d_embedding_token_embedding,
          d_embedding_token_embedding_scale);
}
static int result[M], length, active, parity, position;
static float done[4], fallback;
static int at_limit(void) {
  // Six prompt tokens precede generation. Encoder steps are 80 ms apart.
  return position >= M - 1 || position - 5 >= n + 10;
}
EX(begin) void begin(void) {
  norm(x, y, n, D, saved_norm);
  linear(n, D, H, y, proj, d_encoder_bridge, 0);
  for (int idx = 0; idx < 4; idx++) {
    linear(n, H, H, proj, ck[idx], DW(cross_attention_k_proj), 0);
    norm(ck[idx], ck[idx], n * 8, 128, DW(cross_attention_k_norm));
    linear(n, H, H, proj, cv[idx], DW(cross_attention_v_proj), 0);
  }
  int prompt[] = {13764, 7, 4, 5, 221, 62};
  Beam *first = &beams[0][0];
  memcpy(first->ids, prompt, sizeof(prompt));
  first->score = 0;
  for (int i = 0; i < 4; i++)
    done[i] = -1e30f;
  fallback = -1e30f;
  length = 0;
  active = 1;
  parity = 0;
  position = 5;
}
EX(step) int step(void) {
  if (at_limit())
    return 1;
  int parent[8] = {0}, tokens[8] = {0};
  float best[8];
  for (int i = 0; i < 8; i++)
    best[i] = -1e30f;
  Beam *src = beams[parity], *dst = beams[1 - parity];
  decode(src, position, active);
  for (int r = 0; r < active; r++) {
    float *logits = all_logits + r * 16384;
    float max = -1e30f, total = 0;
    for (int i = 0; i < 16384; i++)
      if (logits[i] > max)
        max = logits[i];
    for (int i = 0; i < 16384; i++)
      total += expf(logits[i] - max);
    float base = src[r].score - max - logf(total);
    // Reuse the output buffer until the first natural EOS replaces this
    // fallback. Never promote a forced stop into the live beam search.
    if (done[0] < -1e20f) {
      float stop = (base + logits[3]) / sqrtf((float)(position - 4));
      if (stop > fallback) {
        fallback = stop;
        length = position - 5;
        memcpy(result, src[r].ids + 6, length * sizeof(int));
      }
    }
    for (int i = 0; i < 16384; i++) {
      float score = base + logits[i];
      if (score <= best[7])
        continue;
      int h = 7;
      for (; h > 0 && score > best[h - 1]; h--) {
        best[h] = best[h - 1];
        parent[h] = parent[h - 1];
        tokens[h] = tokens[h - 1];
      }
      best[h] = score;
      parent[h] = r;
      tokens[h] = i;
    }
  }
  active = 0;
  for (int i = 0; i < 8 && active < 4; i++) {
    Beam *from = src + parent[i];
    if (tokens[i] == 3) {
      float score = best[i] / (position - 4);
      if (i < 4 && score > done[3]) {
        int h = 3;
        for (; h > 0 && score > done[h - 1]; h--)
          done[h] = done[h - 1];
        done[h] = score;
        if (!h) {
          length = position - 5;
          memcpy(result, from->ids + 6, length * sizeof(int));
        }
      }
      continue;
    }
    Beam *to = dst + active++;
    memcpy(to->ancestry, from->ancestry, (position + 1) * sizeof(int));
    memcpy(to->ids, from->ids, (position + 1) * sizeof(int));
    to->ids[position + 1] = tokens[i];
    to->score = best[i];
  }
  parity = 1 - parity;
  position++;
  return dst[0].score / (position - 5) <= done[3] || at_limit();
}
EX(output) int *output(void) { return result; }
EX(count) int count(void) { return length; }

#include "expand.h"

