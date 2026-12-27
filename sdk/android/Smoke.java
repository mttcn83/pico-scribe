import dev.picoscribe.PicoScribe;
import java.io.DataInputStream;
import java.io.File;
import java.io.FileInputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.Locale;

/** Run on Android with a verified model, raw mono float32 LE clips and word hashes. */
public final class Smoke {
    static void check(boolean ok) {
        if (!ok) throw new AssertionError();
    }

    static String wordHash(String text) throws Exception {
        String words = text.toLowerCase(Locale.ROOT).replaceAll("[^a-z ]", "");
        byte[] digest = MessageDigest.getInstance("SHA-256").digest(words.getBytes(StandardCharsets.UTF_8));
        StringBuilder hash = new StringBuilder();
        for (byte b : digest) hash.append(String.format(Locale.ROOT, "%02x", b & 255));
        return hash.toString();
    }

    public static void main(String[] args) throws Exception {
        check(args.length >= 3 && args.length % 2 == 1);
        check(PicoScribe.abiVersion() == 1);
        File model = new File(args[0]);
        try {
            PicoScribe.transcribe(model, new float[479]);
            throw new AssertionError("short clip accepted");
        } catch (IllegalArgumentException expected) {}
        try {
            PicoScribe.transcribe(model, new short[961], 2);
            throw new AssertionError("incomplete frame accepted");
        } catch (IllegalArgumentException expected) {}
        check(PicoScribe.transcribe(model, new short[480], 1).isEmpty());
        for (int i = 1; i < args.length; i += 2) {
            File clip = new File(args[i]);
            check(clip.length() % 4 == 0 && clip.length() <= 256000 * 4);
            byte[] bytes = new byte[(int) clip.length()];
            try (DataInputStream in = new DataInputStream(new FileInputStream(clip))) {
                in.readFully(bytes);
            }
            float[] pcm = new float[bytes.length / 4];
            ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(pcm);
            String text = PicoScribe.transcribe(model, pcm);
            check(wordHash(text).equals(args[i + 1]));
            short[] mono = new short[pcm.length], stereo = new short[2 * pcm.length];
            for (int j = 0; j < pcm.length; j++) {
                mono[j] = (short) Math.max(-32768, Math.min(32767, Math.round(pcm[j] * 32768)));
                stereo[2 * j] = stereo[2 * j + 1] = mono[j];
            }
            check(wordHash(PicoScribe.transcribe(model, mono, 1)).equals(args[i + 1]));
            check(wordHash(PicoScribe.transcribe(model, stereo, 2)).equals(args[i + 1]));
            System.out.println(clip.getName() + " passed, lastOffload=" + PicoScribe.lastOffload());
        }
    }
}
