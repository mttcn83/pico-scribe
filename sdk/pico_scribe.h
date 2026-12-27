#ifndef PICO_SCRIBE_H
#define PICO_SCRIBE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    PICO_SCRIBE_OK = 0,
    PICO_SCRIBE_INVALID = -1,
    PICO_SCRIBE_MODEL = -2,
    PICO_SCRIBE_BUFFER = -3,
    PICO_SCRIBE_BUSY = -4,
    PICO_SCRIBE_ENCODING = -5
};

#define PICO_SCRIBE_ABI_VERSION 1
#define PICO_SCRIBE_RATE 16000
#define PICO_SCRIBE_MIN_SAMPLES 480
#define PICO_SCRIBE_MAX_SAMPLES 256000
#define PICO_SCRIBE_TEXT_BYTES 8192
#define PICO_SCRIBE_ACCELERATOR 1
#define PICO_SCRIBE_GPU 2

#if defined(_WIN32) && defined(PICO_SCRIBE_BUILD_DLL)
#define PICO_SCRIBE_API __declspec(dllexport)
#elif defined(__GNUC__)
#define PICO_SCRIBE_API __attribute__((visibility("default")))
#else
#define PICO_SCRIBE_API
#endif

/* Major C ABI number. Existing functions retain their signatures and codes. */
PICO_SCRIBE_API
int pico_scribe_abi_version(void);

/* Synchronous, one utterance at a time. Supply a verified local Nano.bin
 * path (UTF-8 on Windows, filesystem encoding elsewhere)
 * and normalized mono 16 kHz floats. The caller owns all buffers. Capacity
 * includes the UTF-8 terminator. On error a writable output is cleared.
 * No arguments may overlap. See sdk/README.md for the model and license. */
PICO_SCRIBE_API
int pico_scribe_transcribe(const char *model_path, const float *pcm,
                           size_t samples, char *text, size_t capacity);

/* Interleaved signed 16-bit samples at 16 kHz. frames is the count per
 * channel. Pass exactly one or two channels. Other rules match the float API.
 * If a stereo sum nearly cancels, use the stronger input channel instead. */
PICO_SCRIBE_API
int pico_scribe_transcribe_s16(const char *model_path, const int16_t *pcm,
                              size_t frames, unsigned channels,
                              char *text, size_t capacity);

/* Process-wide bit mask for the last successful call. Zero means CPU only.
 * A device classified as an accelerator can be an NPU or a DSP. */
PICO_SCRIBE_API
int pico_scribe_last_offload(void);

#ifdef __cplusplus
}
#endif
#endif
