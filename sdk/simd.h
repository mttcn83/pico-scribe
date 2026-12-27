// Native equivalents for the portable core's 128-bit operations.
// Same-width vector casts reinterpret bits. Only convertvector changes values.
#include <stdint.h>
#include <string.h>

#if defined(__FAST_MATH__)
#error Fast math can produce empty transcripts. Compile without -ffast-math.
#endif

#if defined(__ANDROID__) && __ANDROID_API__ >= 29
#define PS_ANDROID_NN 1
#include <android/NeuralNetworks.h>
#include <stdlib.h>
#endif

#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error Pico Scribe weights require little-endian storage
#endif

typedef uint32_t v128_t __attribute__((vector_size(16)));
typedef int32_t i32x4 __attribute__((vector_size(16)));
typedef float f32x4 __attribute__((vector_size(16)));
typedef int16_t i16x8 __attribute__((vector_size(16)));
typedef uint8_t u8x16 __attribute__((vector_size(16)));
typedef int8_t i8x16 __attribute__((vector_size(16)));
typedef int8_t i8x8 __attribute__((vector_size(8)));

static inline v128_t wasm_v128_load(const void *p) {
    v128_t z;
    memcpy(&z, p, 16);
    return z;
}
static inline void wasm_v128_store(void *p, v128_t z) { memcpy(p, &z, 16); }
static inline v128_t wasm_v128_load64_zero(const void *p) {
    v128_t z = {0};
    memcpy(&z, p, 8);
    return z;
}
static inline v128_t wasm_v128_load32_zero(const void *p) {
    v128_t z = {0};
    memcpy(&z, p, 4);
    return z;
}
static inline v128_t wasm_i16x8_load8x8(const void *p) {
    i8x8 z;
    memcpy(&z, p, 8);
    return (v128_t)__builtin_convertvector(z, i16x8);
}
static inline v128_t wasm_i32x4_splat(uint32_t z) { return (v128_t){z,z,z,z}; }
static inline v128_t wasm_f32x4_splat(float z) { return (v128_t)(f32x4){z,z,z,z}; }
static inline v128_t wasm_i16x8_splat(uint16_t z) { return wasm_i32x4_splat(z * 0x10001u); }
static inline v128_t wasm_i8x16_splat(uint8_t z) { return wasm_i32x4_splat(z * 0x1010101u); }

#define wasm_v128_and(a,b) ((a) & (b))
#define wasm_v128_or(a,b) ((a) | (b))
#define wasm_u32x4_shr(a,s) ((a) >> (s))
#define wasm_i32x4_shl(a,s) ((a) << (s))
#define wasm_i32x4_add(a,b) ((a) + (b))
#define wasm_i8x16_add(a,b) ((v128_t)((u8x16)(a) + (u8x16)(b)))
#define wasm_i16x8_sub(a,b) ((v128_t)((i16x8)(a) - (i16x8)(b)))
#define wasm_f32x4_add(a,b) ((v128_t)((f32x4)(a) + (f32x4)(b)))
#define wasm_f32x4_mul(a,b) ((v128_t)((f32x4)(a) * (f32x4)(b)))
#define wasm_f32x4_extract_lane(x,i) (((f32x4)(x))[i])
#define wasm_f32x4_convert_i32x4(x) ((v128_t)__builtin_convertvector((i32x4)(x), f32x4))
#define wasm_i16x8_shuffle(a,b,...) \
    ((v128_t)__builtin_shufflevector((i16x8)(a), (i16x8)(b), __VA_ARGS__))

#define PS_EXTEND(x,from,to,...) \
    ((v128_t)__builtin_convertvector(__builtin_shufflevector((from)(x), (from)(x), __VA_ARGS__), to))
#define wasm_u16x8_extend_low_u8x16(x) PS_EXTEND(x,u8x16,i16x8,0,1,2,3,4,5,6,7)
#define wasm_u16x8_extend_high_u8x16(x) PS_EXTEND(x,u8x16,i16x8,8,9,10,11,12,13,14,15)
#define wasm_i16x8_extend_low_i8x16(x) PS_EXTEND(x,i8x16,i16x8,0,1,2,3,4,5,6,7)
#define wasm_i32x4_extend_low_i16x8(x) PS_EXTEND(x,i16x8,i32x4,0,1,2,3)
#define wasm_i32x4_extend_high_i16x8(x) PS_EXTEND(x,i16x8,i32x4,4,5,6,7)
