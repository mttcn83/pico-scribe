"""Conservative file VAD. Keep the entire context of accepted English speech."""

import numpy as np
import _webrtcvad as vad


def has_voice(pcm):
    """20 ms WebRTC frames, independent of volume and previous utterances."""
    count = len(pcm) // 320
    if count < 2:
        return False
    frames = pcm[: count * 320].reshape(-1, 320)
    energy = np.einsum("ij,ij->i", frames, frames)
    peak = float(energy.max())
    if peak < 3.2e-7:
        return False
    # Continuous tones and stationary hiss can trigger WebRTC on startup.
    # Only reject *strongly* stationary signals over a sustained interval.
    if count >= 20:
        mean = float(energy.mean())
        if mean * count < peak * 1.02 or (
            peak < 1.39 * mean and float(energy.std()) < 0.105 * mean
        ):
            return False
    detector = vad.create()
    vad.init(detector)
    vad.set_mode(detector, 1)
    gain = min(8e6, 36000 / (peak**0.5))
    hits = 0
    # Convert in short groups so long clips with early speech need little work.
    for i in range(0, count, 25):
        if not hits and energy[i : i + 25].max() < peak * 1e-6:
            continue
        buf = (frames[i : i + 25] * gain).clip(-32767, 32767).astype("<i2")
        for f in buf:
            if vad.process(detector, 16000, f, 320):
                hits += 1
                if hits >= min(count, 3):
                    return True
    return False
