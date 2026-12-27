// Build as one translation unit with the generated source on the include path.
// This exercises the real dispatch code without exposing test hooks in the ABI.
#include "pico_scribe.c"

#ifdef PS_X86
enum { INPUTS = 256, OUTPUTS = 130, ROWS = 31 };
static W bf[INPUTS * OUTPUTS], offsets[OUTPUTS];
static int8_t bytes[INPUTS * OUTPUTS];
static float src[ROWS * INPUTS], scales[OUTPUTS];
static float ref[ROWS * OUTPUTS], got[ROWS * OUTPUTS];

static int check(int rows, int quant, int bias) {
    // Exactly representable values keep the test sensitive to wrong lanes,
    // skipped tiles and stale writes without depending on FMA rounding.
    memset(got, 0xff, sizeof(got));
    memset(ref, 0xff, sizeof(ref));
    if (quant) {
        ps_linearq_serial(rows, INPUTS, OUTPUTS, src, ref, bytes, scales);
        linearq(rows, INPUTS, OUTPUTS, src, got, bytes, scales);
    } else {
        W *b = bias ? offsets : NULL;
        ps_linear_serial(rows, INPUTS, OUTPUTS, src, ref, bf, b);
        linear(rows, INPUTS, OUTPUTS, src, got, bf, b);
    }
    if (!memcmp(got, ref, sizeof(ref))) return 0;
    fprintf(stderr, "Projection mismatch, rows=%d quantized=%d bias=%d\n", rows, quant, bias);
    return 1;
}
#endif

int main(void) {
#ifdef PS_X86
    for (int i = 0; i < INPUTS * OUTPUTS; ++i) {
        bf[i] = (i % 7 ? 0x3f80 : 0xbf80) + (i % 4) * 32;
        bytes[i] = i % 251 - 125;
    }
    for (int i = 0; i < INPUTS * ROWS; ++i) src[i] = (i % 11 - 5) * 0.125f;
    for (int i = 0; i < OUTPUTS; ++i) {
        offsets[i] = 0x3f00 + (i % 5) * 16;
        scales[i] = (i % 7 + 1) * 0.03125f;
    }
    for (int round = 0; round < 3; ++round) {
        for (int rows = 1; rows <= ROWS; ++rows) {
            if (check(rows, 0, 0) || check(rows, 0, 1)) return 1;
            if ((rows == 1 || rows == 4 || rows == 6) && check(rows, 1, 0)) return 1;
        }
        ps_close_worker();
    }
    printf("Projection checks passed (%s)\n", ps_has_avx() ? "AVX2 + FMA" : "portable");
#endif
    return 0;
}
