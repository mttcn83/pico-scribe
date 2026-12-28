// Pico Scribe Large CPU inference. Weights are I8 tiles of 16 outputs by 4
// inputs. VPDPBUSD multiplies unsigned activations by signed weights. A
// per-output correction cancels the 128 offset once, leaving exact int32 dot
// products.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <vector>

extern "C" void correction(int n, int k, const int8_t *w, int32_t *dst) {
  const auto shift = _mm256_set1_epi8(-128);
  for (int j = 0; j < n; j += 16) {
    const auto *p = reinterpret_cast<const __m256i *>(w + j * k);
    __m256i a = _mm256_setzero_si256(), b = a;
    for (int i = 0; i < k / 4; i++, p += 2) {
      a = _mm256_dpbusd_avx_epi32(a, shift, _mm256_loadu_si256(p));
      b = _mm256_dpbusd_avx_epi32(b, shift, _mm256_loadu_si256(p + 1));
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + j), a);
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + j + 8), b);
  }
}

template <int R>
static inline void block(int n, int k, int j, const uint8_t *x, const float *xs,
                         const int8_t *w, const float *ws,
                         const int32_t *offset, float *y) {
  __m256i lo[R], hi[R];
  for (int r = 0; r < R; ++r) {
    lo[r] = _mm256_setzero_si256();
    hi[r] = lo[r];
  }
  const auto *p = reinterpret_cast<const __m256i *>(w + j * k);
  for (int i = 0; i < k; i += 4, p += 2) {
    auto a = _mm256_loadu_si256(p), b = _mm256_loadu_si256(p + 1);
    for (int r = 0; r < R; ++r) {
      int32_t bits;
      std::memcpy(&bits, x + r * k + i, 4);
      auto v = _mm256_set1_epi32(bits);
      lo[r] = _mm256_dpbusd_avx_epi32(lo[r], v, a);
      hi[r] = _mm256_dpbusd_avx_epi32(hi[r], v, b);
    }
  }
  for (int r = 0; r < R; ++r) {
    auto scale = _mm256_set1_ps(xs[r]);
    auto write = [&](int t, __m256i value) {
      auto c =
          _mm256_loadu_si256(reinterpret_cast<const __m256i *>(offset + j + t));
      auto d = _mm256_cvtepi32_ps(_mm256_sub_epi32(value, c));
      _mm256_storeu_ps(
          y + r * n + j + t,
          _mm256_mul_ps(_mm256_mul_ps(d, scale), _mm256_loadu_ps(ws + j + t)));
    };
    write(0, lo[r]);
    write(8, hi[r]);
  }
}

extern "C" int project(int rows, int n, int k, int threads, const float *src,
                       const int8_t *w, const float *scale,
                       const int32_t *offset, float *out) {
  if (rows < 1 || rows > 4096 || k <= 0 || k > 8192 || k % 8 || n <= 0 ||
      n > 16384 || n % 16 || threads < 1 || threads > 64)
    return 1;
  try {
    thread_local std::vector<uint8_t> storage;
    thread_local std::vector<float> factors;
    storage.resize(rows * k);
    factors.resize(rows);
    auto x = storage.data();
    auto xs = factors.data();
    for (int r = 0; r < rows; ++r) {
      const auto *a = src + r * k;
      __m256 peak = _mm256_setzero_ps();
      for (int i = 0; i < k; i += 8) {
        auto v = _mm256_loadu_ps(a + i);
        peak = _mm256_max_ps(peak, _mm256_andnot_ps(_mm256_set1_ps(-0.f), v));
      }
      alignas(32) float tmp[8];
      _mm256_store_ps(tmp, peak);
      float maxv = std::max(1.e-12f, *std::max_element(tmp, tmp + 8));
      xs[r] = maxv / 127.f;
      auto inv = _mm256_set1_ps(127.f / maxv);
      for (int i = 0; i < k; i += 8) {
        auto q = _mm256_cvtps_epi32(_mm256_mul_ps(inv, _mm256_loadu_ps(a + i)));
        auto pair = _mm_packs_epi32(_mm256_castsi256_si128(q),
                                    _mm256_extracti128_si256(q, 1));
        auto bytes =
            _mm_xor_si128(_mm_packs_epi16(pair, pair), _mm_set1_epi8(-128));
        _mm_storel_epi64(reinterpret_cast<__m128i *>(x + r * k + i), bytes);
      }
    }
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int j = 0; j < n; j += 16) {
      int r = 0;
#define TILE(R)                                                                \
  block<R>(n, k, j, x + r * k, xs + r, w, scale, offset, out + r * n)
      for (; r + 6 <= rows; r += 6)
        TILE(6);
      switch (rows - r) {
      case 5:
        TILE(5);
        break;
      case 4:
        TILE(4);
        break;
      case 3:
        TILE(3);
        break;
      case 2:
        TILE(2);
        break;
      case 1:
        TILE(1);
        break;
      }
#undef TILE
    }
  } catch (...) {
    return 2;
  }
  return 0;
}
