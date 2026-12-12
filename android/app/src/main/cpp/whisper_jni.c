#include <jni.h>
#include <string.h>
#include <stdlib.h>
#include <android/log.h>
#include "whisper.h"

#define TAG "MasrofiWhisper"

JNIEXPORT jlong JNICALL
Java_com_masrofi_app_Whisper_init(JNIEnv *env, jclass clazz, jstring path) {
    const char *p = (*env)->GetStringUTFChars(env, path, NULL);
    struct whisper_context_params cp = whisper_context_default_params();
    cp.use_gpu = false;
    struct whisper_context *ctx = whisper_init_from_file_with_params(p, cp);
    (*env)->ReleaseStringUTFChars(env, path, p);
    if (!ctx) __android_log_print(ANDROID_LOG_ERROR, TAG, "failed to load model");
    return (jlong)(intptr_t)ctx;
}

JNIEXPORT jbyteArray JNICALL
Java_com_masrofi_app_Whisper_transcribe(JNIEnv *env, jclass clazz, jlong handle,
                                        jfloatArray audio, jint threads, jstring prompt) {
    struct whisper_context *ctx = (struct whisper_context *)(intptr_t)handle;
    if (!ctx) return NULL;
    jsize n = (*env)->GetArrayLength(env, audio);
    jfloat *a = (*env)->GetFloatArrayElements(env, audio, NULL);
    const char *pr = (*env)->GetStringUTFChars(env, prompt, NULL);

    struct whisper_full_params wp = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    wp.language = "ar";
    wp.translate = false;
    wp.n_threads = threads;
    wp.no_timestamps = true;
    wp.no_context = true;
    wp.single_segment = false;
    wp.print_progress = false;
    wp.print_realtime = false;
    wp.print_special = false;
    wp.print_timestamps = false;
    wp.suppress_blank = true;
    wp.initial_prompt = pr;

    int r = whisper_full(ctx, wp, a, n);
    (*env)->ReleaseFloatArrayElements(env, audio, a, JNI_ABORT);

    size_t cap = 8192, len = 0;
    char *buf = (char *)malloc(cap);
    buf[0] = 0;
    if (r == 0) {
        int ns = whisper_full_n_segments(ctx);
        for (int i = 0; i < ns; i++) {
            const char *t = whisper_full_get_segment_text(ctx, i);
            size_t l = strlen(t);
            if (len + l + 1 >= cap) break;
            memcpy(buf + len, t, l);
            len += l;
            buf[len] = 0;
        }
    } else {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "whisper_full failed: %d", r);
    }
    (*env)->ReleaseStringUTFChars(env, prompt, pr);
    jbyteArray out = (*env)->NewByteArray(env, (jsize)len);
    (*env)->SetByteArrayRegion(env, out, 0, (jsize)len, (const jbyte *)buf);
    free(buf);
    return out;
}
