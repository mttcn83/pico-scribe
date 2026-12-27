package dev.picoscribe;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.util.Objects;

/** Blocking on-device recognition. Invoke from a worker thread. */
public final class PicoScribe {
    static { System.loadLibrary("pico_scribe"); }
    private PicoScribe() {}

    public static final int ACCELERATOR = 1;
    public static final int GPU = 2;

    public static String transcribe(File model, float[] pcm) {
        Objects.requireNonNull(pcm, "pcm");
        byte[] path = model.getAbsolutePath().getBytes(StandardCharsets.UTF_8);
        byte[] text = new byte[8192];
        return decode(recognize(path, pcm, text), text);
    }

    /** Interleaved signed 16-bit PCM at 16 kHz, one or two channels. */
    public static String transcribe(File model, short[] pcm, int channels) {
        Objects.requireNonNull(pcm, "pcm");
        byte[] path = model.getAbsolutePath().getBytes(StandardCharsets.UTF_8);
        byte[] text = new byte[8192];
        return decode(recognizeS16(path, pcm, channels, text), text);
    }

    private static String decode(int status, byte[] text) {
        if (status == -1) throw new IllegalArgumentException("Invalid 16 kHz audio or path");
        if (status == -2) throw new IllegalStateException("Can't read the Pico Scribe model");
        if (status == -4) throw new IllegalStateException("Pico Scribe is busy");
        if (status != 0) throw new IllegalStateException("Pico Scribe error " + status);
        int end = 0;
        while (end < text.length && text[end] != 0) end++;
        return new String(text, 0, end, StandardCharsets.UTF_8);
    }

    private static native int recognize(byte[] path, float[] pcm, byte[] text);
    private static native int recognizeS16(byte[] path, short[] pcm, int channels, byte[] text);
    public static native int abiVersion();
    public static native int lastOffload();
}
