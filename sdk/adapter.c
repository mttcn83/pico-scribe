// Appended to the portable core by generate.py. Its workspaces are shared.
// Avoid collisions with system headers included after the portable core.
#undef D
#undef S
#undef T
#undef M
#undef H
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdlib.h>
#endif

#include "project.h"

static FILE *ps_open(const char *path) {
#ifdef _WIN32
    int count = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, NULL, 0);
    if (!count) return NULL;
    wchar_t *wide = malloc((size_t)count * sizeof(*wide));
    if (!wide) return NULL;
    FILE *file = NULL;
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, wide, count))
        file = _wfopen(wide, L"rb");
    free(wide);
    return file;
#else
    return fopen(path, "rb");
#endif
}

static atomic_flag ps_busy = ATOMIC_FLAG_INIT;
static atomic_int ps_last;

int pico_scribe_abi_version(void) { return PICO_SCRIBE_ABI_VERSION; }
int pico_scribe_last_offload(void) { return atomic_load(&ps_last); }

static int ps_decode(char *text, size_t capacity) {
    unsigned char buf[PICO_SCRIBE_TEXT_BYTES];
    size_t used = 0;
    for (int i = 0; i < count(); i++) {
        unsigned id = (unsigned)output()[i];
        if (id >= 16384) return PICO_SCRIBE_ENCODING;
        unsigned start_byte = ps_offsets[id];
        unsigned bytes = ps_offsets[id + 1] - start_byte;
        if (bytes >= sizeof(buf) - used) return PICO_SCRIBE_BUFFER;
        memcpy(buf + used, ps_tokens + start_byte, bytes);
        used += bytes;
    }
    // Byte fallback tokens can cross token boundaries. Validate after joining.
    for (size_t i = 0; i < used;) {
        unsigned lead = buf[i++];
        if (!lead) return PICO_SCRIBE_ENCODING;
        if (lead < 128) continue;
        if (lead < 0xc2 || lead > 0xf4) return PICO_SCRIBE_ENCODING;
        unsigned extra = lead < 0xe0 ? 1 : lead < 0xf0 ? 2 : 3;
        if (used - i < extra ||
            (lead == 0xe0 && buf[i] < 0xa0) || (lead == 0xed && buf[i] >= 0xa0) ||
            (lead == 0xf0 && buf[i] < 0x90) || (lead == 0xf4 && buf[i] >= 0x90))
            return PICO_SCRIBE_ENCODING;
        while (extra--)
            if ((buf[i++] & 0xc0) != 0x80) return PICO_SCRIBE_ENCODING;
    }
    size_t first = 0;
    while (first < used && buf[first] <= ' ') first++;
    while (used > first && buf[used - 1] <= ' ') used--;
    if (used - first >= capacity) return PICO_SCRIBE_BUFFER;
    memcpy(text, buf + first, used - first);
    text[used - first] = 0;
    return PICO_SCRIBE_OK;
}

static int ps_run(FILE *file, const float *pcm, size_t samples, char *text, size_t capacity) {
    if (fseek(file, 0, SEEK_END) || ftell(file) != PS_MODEL_BYTES ||
        fseek(file, 0, SEEK_SET)) return PICO_SCRIBE_MODEL;
    uint32_t peak = 0;
    for (size_t i = 0; i < samples; i++) {
        uint32_t bits;
        memcpy(&bits, pcm + i, sizeof(bits));
        bits &= 0x7fffffff;
        if (bits > 0x3f800000) return PICO_SCRIBE_INVALID;
        peak |= bits;
    }
    if (!peak) return PICO_SCRIBE_OK;
    if (fread(front_ptr(), 1, FRONT_BYTES, file) != FRONT_BYTES ||
        fread(decoder_ptr(), 1, decoder_bytes(), file) != sizeof(decoder) ||
        fseek(file, CROSS_BYTES, SEEK_CUR)) return PICO_SCRIBE_MODEL;
    if (wave() != pcm) memcpy(wave(), pcm, samples * sizeof(float));
    if (!prepare(0, (int)samples)) return PICO_SCRIBE_INVALID;

    // Packed layers expand in place. Cross-attention reuses the same bank last.
    for (int i = 0; i < 24; i++) {
        size_t bytes = ps_layers[i];
        unsigned char *dest = expand_ptr() + (PACKED_BYTES - bytes);
        if (fread(dest, 1, bytes, file) != bytes) return PICO_SCRIBE_MODEL;
        expand_block(i);
        block(i);
    }
    if (fseek(file, FRONT_BYTES + decoder_bytes(), SEEK_SET) ||
        fread(cross_ptr(), 1, CROSS_BYTES, file) != CROSS_BYTES) return PICO_SCRIBE_MODEL;
    begin();
    while (!step()) {}
    return ps_decode(text, capacity);
}

static void ps_convert(const int16_t *pcm, size_t frames, unsigned channels) {
    float *dst = wave();
    if (channels == 1) {
        for (size_t i = 0; i < frames; ++i) dst[i] = pcm[i] * (1.f / 32768);
        return;
    }
    // Use 64-bit totals so even full-scale, 16-second captures fit exactly.
    int64_t left = 0, right = 0, sum = 0;
    for (size_t i = 0; i < frames; ++i) {
        int64_t a = pcm[2 * i], b = pcm[2 * i + 1];
        left += a * a;
        right += b * b;
        sum += (a + b) * (a + b);
        dst[i] = (float)(a + b) * (1.f / 65536);
    }
    // The sum has lost at least 90% of the two channels' combined power.
    if (10 * sum < left + right) {
        size_t side = right > left;
        for (size_t i = 0; i < frames; ++i)
            dst[i] = pcm[2 * i + side] * (1.f / 32768);
    }
}

static int ps_transcribe(const char *model_path, const void *pcm, size_t samples,
                         unsigned s16_channels, char *text, size_t capacity) {
    if (!text || !capacity) return PICO_SCRIBE_BUFFER;
    text[0] = 0;
    if (!model_path || !*model_path || !pcm || samples < PICO_SCRIBE_MIN_SAMPLES ||
        samples > PICO_SCRIBE_MAX_SAMPLES) return PICO_SCRIBE_INVALID;
    if (atomic_flag_test_and_set(&ps_busy)) return PICO_SCRIBE_BUSY;
    ps_offload = 0;
    FILE *file = ps_open(model_path);
    int status = PICO_SCRIBE_MODEL;
    if (file) {
        const float *input = pcm;
        if (s16_channels) {
            ps_convert(pcm, samples, s16_channels);
            input = wave();
        }
        status = ps_run(file, input, samples, text, capacity);
    }
    if (file) fclose(file);
    ps_close_worker();
    ps_release_plans();
    if (status == PICO_SCRIBE_OK) atomic_store(&ps_last, ps_offload);
    atomic_flag_clear(&ps_busy);
    return status;
}

int pico_scribe_transcribe(const char *model_path, const float *pcm,
                           size_t samples, char *text, size_t capacity) {
    return ps_transcribe(model_path, pcm, samples, 0, text, capacity);
}

int pico_scribe_transcribe_s16(const char *model_path, const int16_t *pcm,
                              size_t frames, unsigned channels,
                              char *text, size_t capacity) {
    if (!text || !capacity) return PICO_SCRIBE_BUFFER;
    if (channels != 1 && channels != 2) {
        text[0] = 0;
        return PICO_SCRIBE_INVALID;
    }
    return ps_transcribe(model_path, pcm, frames, channels, text, capacity);
}
