#include <jni.h>
#include <limits.h>
#include <string.h>
#include "pico_scribe.h"

static jint ps_recognize(JNIEnv *env, jbyteArray path, jfloatArray pcm,
                         jshortArray pcm16, jint channels, jbyteArray output) {
    if (!path || (!pcm && !pcm16) || !output || (channels != 1 && channels != 2))
        return PICO_SCRIBE_INVALID;
    jsize size = (*env)->GetArrayLength(env, path);
    jsize samples = (*env)->GetArrayLength(env, pcm ? pcm : pcm16);
    char name[PATH_MAX], text[PICO_SCRIBE_TEXT_BYTES];
    if (size <= 0 || size >= PATH_MAX || samples % channels ||
        samples / channels < PICO_SCRIBE_MIN_SAMPLES ||
        samples / channels > PICO_SCRIBE_MAX_SAMPLES) return PICO_SCRIBE_INVALID;
    if ((*env)->GetArrayLength(env, output) < PICO_SCRIBE_TEXT_BYTES)
        return PICO_SCRIBE_BUFFER;
    (*env)->GetByteArrayRegion(env, path, 0, size, (jbyte *)name);
    if ((*env)->ExceptionCheck(env) || memchr(name, 0, size)) return PICO_SCRIBE_INVALID;
    name[size] = 0;
    int status;
    if (pcm) {
        jfloat *data = (*env)->GetFloatArrayElements(env, pcm, NULL);
        if (!data) return PICO_SCRIBE_INVALID;
        status = pico_scribe_transcribe(name, data, samples, text, sizeof(text));
        (*env)->ReleaseFloatArrayElements(env, pcm, data, JNI_ABORT);
    } else {
        jshort *data = (*env)->GetShortArrayElements(env, pcm16, NULL);
        if (!data) return PICO_SCRIBE_INVALID;
        status = pico_scribe_transcribe_s16(name, data, samples / channels, channels,
                                            text, sizeof(text));
        (*env)->ReleaseShortArrayElements(env, pcm16, data, JNI_ABORT);
    }
    if (status == PICO_SCRIBE_OK)
        (*env)->SetByteArrayRegion(env, output, 0, (jsize)strlen(text) + 1, (jbyte *)text);
    return status;
}

JNIEXPORT jint JNICALL Java_dev_picoscribe_PicoScribe_recognize(
    JNIEnv *env, jclass cls, jbyteArray path, jfloatArray pcm, jbyteArray output) {
    (void)cls;
    return ps_recognize(env, path, pcm, NULL, 1, output);
}

JNIEXPORT jint JNICALL Java_dev_picoscribe_PicoScribe_recognizeS16(
    JNIEnv *env, jclass cls, jbyteArray path, jshortArray pcm, jint channels, jbyteArray output) {
    (void)cls;
    return ps_recognize(env, path, NULL, pcm, channels, output);
}

JNIEXPORT jint JNICALL Java_dev_picoscribe_PicoScribe_abiVersion(JNIEnv *env, jclass cls) {
    (void)env;
    (void)cls;
    return pico_scribe_abi_version();
}

JNIEXPORT jint JNICALL Java_dev_picoscribe_PicoScribe_lastOffload(JNIEnv *env, jclass cls) {
    (void)env;
    (void)cls;
    return pico_scribe_last_offload();
}
