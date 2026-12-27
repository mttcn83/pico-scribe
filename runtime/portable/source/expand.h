#include <stdint.h>
#include <string.h>
#include <wasm_simd128.h>

// Scales are finite and nonnegative IEEE binary16 values, one per 32 or 64 weights.
static inline v128_t nano_scale(const unsigned char *p) {
  uint16_t h;
  memcpy(&h, p, 2);
  if (h < 0x400)
    return wasm_f32x4_splat((float)h * 0x1p-24f);
  return wasm_i32x4_splat(((uint32_t)h << 13) + 0x38000000u);
}

// BF16 round-to-nearest-even. The float product is exact for half scales
// and signed six-bit integers, including halfway cases.
static inline v128_t nano_product(v128_t q, v128_t scale) {
  v128_t f = wasm_f32x4_mul(wasm_f32x4_convert_i32x4(q), scale);
  v128_t odd = wasm_v128_and(wasm_u32x4_shr(f, 16), wasm_i32x4_splat(1));
  return wasm_i32x4_add(wasm_i32x4_add(f, wasm_i32x4_splat(0x7fff)), odd);
}
static inline void nano_expand8(unsigned char *p, v128_t x, v128_t scale) {
  v128_t q = wasm_i16x8_sub(x, wasm_i16x8_splat(32));
  v128_t a = nano_product(wasm_i32x4_extend_low_i16x8(q), scale);
  v128_t b = nano_product(wasm_i32x4_extend_high_i16x8(q), scale);
  wasm_v128_store(p, wasm_i16x8_shuffle(a, b, 1, 3, 5, 7, 9, 11, 13, 15));
}
static inline void nano_expand16(unsigned char *p, v128_t q, v128_t scale) {
  nano_expand8(p, wasm_u16x8_extend_low_u8x16(q), scale);
  nano_expand8(p + 16, wasm_u16x8_extend_high_u8x16(q), scale);
}
#if defined(__wasm_simd128__)
// During expansion b is unused. Store low and high BF16 bytes separately
// so one byte shuffle can select sixteen products for a shared half scale.
static inline void nano_build_lut(int bits) {
  _Static_assert(sizeof(b) >= 32768 * 32, "scale table exceeds activation scratch");
  v128_t codes = wasm_i8x16_add(wasm_i8x16_splat(bits == 4 ? 24 : 16),
      wasm_i8x16_make(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15));
  for (uint32_t i = 0; i < 32768; ++i) {
    unsigned char products[32];
    nano_expand16(products, codes, nano_scale((const unsigned char *)&i));
    v128_t p = wasm_v128_load(products), q = wasm_v128_load(products + 16);
    unsigned char *lut = (unsigned char *)b + i * 32;
    wasm_v128_store(lut, wasm_i8x16_shuffle(p, q, 0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30));
    wasm_v128_store(lut + 16, wasm_i8x16_shuffle(p, q, 1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31));
  }
}

static inline const unsigned char *nano_lut(const unsigned char *h) {
  uint16_t i;
  memcpy(&i, h, 2);
  return (const unsigned char *)b + (i & 32767) * 32;
}

static inline void nano_lookup(unsigned char *out, v128_t codes, const unsigned char *lut, int bits) {
  v128_t idx = codes;
  if (bits == 5) {
    // Store -16 through -1 once. Reflect positive codes, flip their sign,
    // and let strict swizzle handle index 16 (a zero coefficient).
    idx = wasm_u8x16_min(codes, wasm_i8x16_sub(wasm_i8x16_splat(32), codes));
  }
  v128_t lo = wasm_i8x16_swizzle(wasm_v128_load(lut), idx);
  v128_t hi = wasm_i8x16_swizzle(wasm_v128_load(lut + 16), idx);
  if (bits == 5)
    hi = wasm_v128_xor(hi, wasm_v128_and(wasm_u8x16_gt(codes, wasm_i8x16_splat(16)),
                                        wasm_i8x16_splat(0x80)));
  wasm_v128_store(out, wasm_i8x16_shuffle(lo, hi, 0,16,1,17,2,18,3,19,4,20,5,21,6,22,7,23));
  wasm_v128_store(out + 16, wasm_i8x16_shuffle(lo, hi, 8,24,9,25,10,26,11,27,12,28,13,29,14,30,15,31));
}
#endif

static inline void expand5_block(void) {
  const unsigned char *src = bank() + BANK_BYTES - (TAIL_BYTES + 921600 + 9216000);
  unsigned char *dst = bank(), *header = (unsigned char *)a;
  _Static_assert(sizeof(a) >= (TAIL_BYTES + 921600), "activation buffer too small");
  memcpy(header, src, (TAIL_BYTES + 921600));
  const unsigned char *scales = header + TAIL_BYTES;
  const unsigned char *data = src + (TAIL_BYTES + 921600);
  // Two 16-lane vectors per plane. Rebase the five-bit codes so the
  // conversion helper can share the six-bit round-to-nearest-even path.
  const v128_t mask = wasm_i8x16_splat(31);
#if defined(__wasm_simd128__)
  nano_build_lut(5);
#else
  const v128_t bias = wasm_i8x16_splat(16);
#endif
  for (int tile = 0; tile < 57600; ++tile) {
    for (int lane=0; lane<32; lane+=16) {
      const unsigned char *p = data + tile * 160 + lane;
      unsigned char *out = dst + tile * 512 + 2*lane;
      v128_t w0 = wasm_v128_load(p), w1 = wasm_v128_load(p+32);
      v128_t w2 = wasm_v128_load(p+64), w3 = wasm_v128_load(p+96);
      v128_t w4 = wasm_v128_load(p+128);
      // Shifting in 32-bit lanes needs a mask on both operands to
      // discard the neighbouring byte's carry.
#define PART(lo, hi, n) wasm_v128_or(                                      \
        wasm_v128_and(wasm_u32x4_shr(lo,n), wasm_i8x16_splat(255 >> (n))),  \
        wasm_v128_and(wasm_i32x4_shl(hi,8-(n)), wasm_i8x16_splat(31 & (255 << (8-(n))))))
#if defined(__wasm_simd128__)
#define CODE(i,v) nano_lookup(out + 64*(i), wasm_v128_and(mask,(v)), \
                             nano_lut(scales + tile*16 + 2*(i)), 5)
#else
#define CODE(i,v) nano_expand16(out + 64*(i),                               \
        wasm_i8x16_add(bias,wasm_v128_and(mask,(v))),nano_scale(scales + tile*16 + 2*(i)))
#endif
      CODE(0,w0);
      CODE(1,PART(w0,w1,5));
      CODE(2,wasm_u32x4_shr(w1,2));
      CODE(3,PART(w1,w2,7));
      CODE(4,PART(w2,w3,4));
      CODE(5,wasm_u32x4_shr(w3,1));
      CODE(6,PART(w3,w4,6));
      CODE(7,wasm_u32x4_shr(w4,3));
#undef CODE
#undef PART
    }
  }
  memcpy(dst + 29491200,header,TAIL_BYTES);
}

// Two adjacent groups of 32 codes share a 32-byte plane, low nibble first.
// Reuse the live activation workspace and the existing BF16 rounding helper.
static inline void expand4_block(void) {
  const unsigned char *src = bank() + BANK_BYTES - (TAIL_BYTES + 921600 + 7372800);
  unsigned char *dst = bank(), *header = (unsigned char *)a;
  _Static_assert(sizeof(a) >= (TAIL_BYTES + 921600), "activation buffer too small");
  memcpy(header, src, (TAIL_BYTES + 921600));
  const unsigned char *scales = header + TAIL_BYTES;
  const unsigned char *data = src + (TAIL_BYTES + 921600);
  // The 6-bit helper subtracts 32, while a 4-bit code needs a bias of 8.
  const v128_t mask = wasm_i8x16_splat(15);
#if defined(__wasm_simd128__)
  nano_build_lut(4);
#else
  const v128_t bias = wasm_i8x16_splat(24);
#endif
  for (int pair = 0; pair < 230400; ++pair) {
#if defined(__wasm_simd128__)
    const unsigned char *s0 = nano_lut(scales + 4 * pair);
    const unsigned char *s1 = nano_lut(scales + 4 * pair + 2);
#else
    v128_t s0 = nano_scale(scales + 4 * pair);
    v128_t s1 = nano_scale(scales + 4 * pair + 2);
#endif
    for (int lane = 0; lane < 32; lane += 16) {
      v128_t codes = wasm_v128_load(data + pair * 32 + lane);
      v128_t lo = wasm_v128_and(codes, mask);
      v128_t hi = wasm_v128_and(wasm_u32x4_shr(codes, 4), mask);
      unsigned char *out = dst + pair * 128 + 2 * lane;
#if defined(__wasm_simd128__)
      nano_lookup(out, lo, s0, 4);
      nano_lookup(out + 64, hi, s1, 4);
#else
      nano_expand16(out, wasm_i8x16_add(lo, bias), s0);
      nano_expand16(out + 64, wasm_i8x16_add(hi, bias), s1);
#endif
    }
  }
  memcpy(dst + 29491200, header, TAIL_BYTES);
}

EX(expand_block) void expand_block(int layer_id) {
  if (NANO_4_MASK & (1u << layer_id)) {
    expand4_block();
    return;
  }
  if (NANO_5_MASK & (1u << layer_id)) {
    expand5_block();
    return;
  }
  const unsigned char *src = bank() + BANK_BYTES - (TAIL_BYTES + 460800 + 11059200);
  unsigned char *dst = bank();
  // Packed data occupies the high end of the bank. The low end is
  // overwritten first. Save just the raw tail and scales in an existing
  // intermediate activation buffer while no encoder layer is executing.
  _Static_assert(sizeof(a) >= (TAIL_BYTES + 460800), "activation buffer too small");
  unsigned char *header = (unsigned char *)a;
  memcpy(header, src, (TAIL_BYTES + 460800));
  const unsigned char *scales = header + TAIL_BYTES;
  const unsigned char *data = src + (TAIL_BYTES + 460800);
  // One tile holds four 32-value planes, packed into three 32-byte
  // planes. Each pair shares a scale. Input ends TAIL_BYTES bytes beyond
  // the BF16 plane, so a forward pass never clobbers unread weights.
  for (int tile = 0; tile < 115200; tile++) {
    v128_t s0 = nano_scale(scales + 4 * tile),
           s1 = nano_scale(scales + 4 * tile + 2);
    for (int lane = 0; lane < 32; lane += 16) {
      const unsigned char *p = data + tile * 96 + lane;
      unsigned char *out = dst + tile * 256 + 2 * lane;
      v128_t lo = wasm_v128_load(p), mid = wasm_v128_load(p + 32),
             hi = wasm_v128_load(p + 64);
      v128_t q0 = wasm_v128_and(lo, wasm_i8x16_splat(63));
      v128_t q1 = wasm_v128_or(
          wasm_v128_and(wasm_u32x4_shr(lo, 6), wasm_i8x16_splat(3)),
          wasm_v128_and(wasm_i32x4_shl(mid, 2), wasm_i8x16_splat(60)));
      v128_t q2 = wasm_v128_or(
          wasm_v128_and(wasm_u32x4_shr(mid, 4), wasm_i8x16_splat(15)),
          wasm_v128_and(wasm_i32x4_shl(hi, 4), wasm_i8x16_splat(48)));
      v128_t q3 = wasm_v128_and(wasm_u32x4_shr(hi, 2), wasm_i8x16_splat(63));
      nano_expand16(out, q0, s0);
      nano_expand16(out + 64, q1, s0);
      nano_expand16(out + 128, q2, s1);
      nano_expand16(out + 192, q3, s1);
    }
  }
  memcpy(dst + 29491200, header, TAIL_BYTES);
}
