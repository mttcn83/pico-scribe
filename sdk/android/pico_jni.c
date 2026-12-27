#include <jni.h>
#include <limits.h>
#include <string.h>
#include "pico_scribe.h"

JNIEXPORT jint JNICALL Java_dev_picoscribe_PicoScribe_recognize(
    JNIEnv *env, jclass cls, jbyteArray path, jfloatArray pcm, jbyteArray output) {
    (void)cls;
    if (!path || !pcm || !output) return PICO_SCRIBE_INVALID;
    jsize size = (*env)->GetArrayLength(env, path);
    jsize samples = (*env)->GetArrayLength(env, pcm);
    char name[PATH_MAX], text[PICO_SCRIBE_TEXT_BYTES];
    if (size <= 0 || size >= PATH_MAX || samples < PICO_SCRIBE_MIN_SAMPLES ||
        samples > PICO_SCRIBE_MAX_SAMPLES) return PICO_SCRIBE_INVALID;
    if ((*env)->GetArrayLength(env, output) < PICO_SCRIBE_TEXT_BYTES)
        return PICO_SCRIBE_BUFFER;
    (*env)->GetByteArrayRegion(env, path, 0, size, (jbyte *)name);
    if ((*env)->ExceptionCheck(env) || memchr(name, 0, size)) return PICO_SCRIBE_INVALID;
    name[size] = 0;
    jfloat *data = (*env)->GetFloatArrayElements(env, pcm, NULL);
    if (!data) return PICO_SCRIBE_INVALID;
    int status = pico_scribe_transcribe(name, data, samples, text, sizeof(text));
    (*env)->ReleaseFloatArrayElements(env, pcm, data, JNI_ABORT);
    if (status == PICO_SCRIBE_OK)
        (*env)->SetByteArrayRegion(env, output, 0, (jsize)strlen(text) + 1, (jbyte *)text);
    return status;
}

JNIEXPORT jint JNICALL Java_dev_picoscribe_PicoScribe_lastOffload(JNIEnv *env, jclass cls) {
    (void)env;
    (void)cls;
    return pico_scribe_last_offload();
}
