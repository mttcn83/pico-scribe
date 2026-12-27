// These kernels are dispatched only after runtime AVX2 and FMA checks.
// Keep all vector types local to the target functions. Applications and
// the shared library itself still use the baseline x86-64 ABI.
#ifdef PS_X86
#include <cpuid.h>
#include <immintrin.h>
#define PS_AVX __attribute__((target("avx2,fma")))
#define PS_INLINE PS_AVX static inline __attribute__((always_inline))

// The Zig cross toolchain can leave its compiler runtime's CPU feature
// table empty. Read CPUID directly and check that the OS saves YMM state.
__attribute__((target("xsave"))) static int ps_ymm_enabled(void) {
    return (_xgetbv(0) & 6) == 6;
}

static int ps_has_avx(void) {
    // Only called on the serialized caller thread, before worker dispatch.
    static int available = -1;
    if (available < 0) {
        unsigned a, b, c, d;
        const unsigned required = bit_FMA | bit_OSXSAVE | bit_AVX;
        available = __get_cpuid(1, &a, &b, &c, &d) && (c & required) == required &&
                    ps_ymm_enabled() && __get_cpuid_count(7, 0, &a, &b, &c, &d) &&
                    (b & bit_AVX2);
    }
    return available;
}

PS_INLINE __m256 ps_i8(const int8_t *w) {
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadu_si64(w)));
}

PS_INLINE __m256 ps_bf16(const W *w) {
    __m128i half = _mm_loadu_si128((const __m128i *)w);
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(half), 16));
}

PS_INLINE float ps_sum8(__m256 z) {
    __m128 lo = _mm256_castps256_ps128(z), hi = _mm256_extractf128_ps(z, 1);
    return sum((v128_t)_mm_add_ps(lo, hi));
}

// Decode each pair of weight vectors once for up to six rows. Both formats
// use FP32 activations and accumulation. Fused operations and eight lanes
// change rounding relative to the portable four-lane implementation.
PS_INLINE void ps_tile(int quant, int count, int in, int out, const float *src,
                       float *dst, const W *weights, const W *bias,
                       const int8_t *bytes, const float *scale) {
    __m256 a[6] = {0}, b[6] = {0};
    for (int h = 0; h < in; h += 8) {
        __m256 lo = quant ? ps_i8(bytes + h) : ps_bf16(weights + h);
        __m256 hi = quant ? ps_i8(bytes + in + h) : ps_bf16(weights + in + h);
#pragma clang loop unroll(full)
        for (int r = 0; r < count; r++) {
            __m256 u = _mm256_loadu_ps(src + r * in + h);
            a[r] = _mm256_fmadd_ps(lo, u, a[r]);
            b[r] = _mm256_fmadd_ps(hi, u, b[r]);
        }
    }
#pragma clang loop unroll(full)
    for (int r = 0; r < count; r++) {
        float x = ps_sum8(a[r]), y = ps_sum8(b[r]);
        dst[r * out] = quant ? scale[0] * x : (bias ? f(bias[0]) : 0) + x;
        dst[r * out + 1] = quant ? scale[1] * y : (bias ? f(bias[1]) : 0) + y;
    }
}

PS_AVX static void ps_project_avx(int rows, int in, int out, const float *src, float *dst,
                                  const W *weights, const W *bias, int first, int stop) {
    for (int start = 0; start < rows; start += 10) {
        int end = start + 10 < rows ? start + 10 : rows;
        for (int j = first; j < stop; j += 2) {
            int i = start;
#define TILE(t) ps_tile(0, t, in, out, src + i * in, dst + i * out + j, \
                        weights + j * in, bias ? bias + j : NULL, NULL, NULL)
            for (; i + 5 <= end; i += 5) TILE(5);
            switch (end - i) {
                case 4: TILE(4); break;
                case 3: TILE(3); break;
                case 2: TILE(2); break;
                case 1: TILE(1); break;
            }
#undef TILE
        }
    }
}

PS_AVX static void ps_q_avx(int rows, int in, int out, const float *src, float *dst,
                            const int8_t *weights, const float *scale, int first, int end) {
    for (int j = first; j < end; j += 2) {
#define TILE(t) ps_tile(1, t, in, out, src, dst + j, NULL, NULL, weights + j * in, scale + j)
        switch (rows) {
            case 4: TILE(4); break;
            case 6: TILE(6); break;
            case 1: TILE(1); break;
            default: __builtin_trap();
        }
#undef TILE
    }
}
#undef PS_AVX
#undef PS_INLINE
#endif
