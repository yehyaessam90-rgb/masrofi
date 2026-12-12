package com.masrofi.app;

final class Whisper {
    static { System.loadLibrary("masrofiwhisper"); }
    static native long init(String modelPath);
    static native byte[] transcribe(long handle, float[] audio, int threads, String prompt);
}
