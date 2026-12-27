"""Voice detection and conservative gain correction for mono 16 kHz speech."""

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


def _speech_level(power):
    """Estimate upper phrase power, excluding pauses and stationary signals."""
    if len(power) < 45:  # 450 ms minimum on each side of the pause.
        return 0.0
    active = power[power > power.max() * 0.001]
    if len(active) < 30:
        return 0.0
    lo, hi = len(active) // 5, 9 * len(active) // 10
    ordered = np.partition(active, (lo, hi))
    level = float(ordered[hi])
    if level < ordered[lo] * 10 or np.count_nonzero(active > level * 0.1) < 15:
        return 0.0
    return level


def _voiced(audio):
    """Check for periodicity at 80–400 Hz in two loud, disjoint 30 ms frames."""
    count = len(audio) // 480
    if count < 8:
        return False
    frames = audio[:count * 480].reshape(count, 480)
    power = np.einsum("ij,ij->i", frames, frames)
    hits = 0
    for i in np.argpartition(power, -8)[-8:]:
        centered = frames[i] - frames[i].mean()
        corr = np.correlate(centered, centered, "full")[479:]
        if corr[40:201].max() > 0.35 * corr[0]:
            hits += 1
            if hits >= 2:
                return True
    return False


def level_step(audio):
    """Lift one quiet phrase across a pause with an abrupt gain change.

    Preserve ordinary audio by identity. Never change the sample count, mutate
    the caller's buffer or apply a continuous gain control to the whole clip.
    """
    n = len(audio) // 160
    if n < 90:
        return audio
    frames = audio[:n * 160].reshape(n, 160)
    power = np.einsum("ij,ij->i", frames, frames)
    peak = float(power.max())
    if not np.isfinite(peak) or peak < 0.0016:  # Below -50 dBFS short-term RMS.
        return audio
    loud = np.flatnonzero(power > peak / 40)
    for reverse in (False, True):
        # Analyze whichever end could contain a quiet phrase.
        begin = n - 1 - loud[-1] if reverse else loud[0]
        if begin < 45:
            continue
        p = power[::-1] if reverse else power
        # Find the quietest 30 ms in the half second before the louder phrase.
        start = max(0, begin - 50)
        tail = p[start:begin]
        floor = np.maximum(np.maximum(tail[:-2], tail[1:-1]), tail[2:])
        j = int(floor.argmin())
        cut = start + j + 1
        soft = _speech_level(p[:cut])
        if soft < 1.6e-6 or floor[j] > 0.01 * soft:
            continue
        # Reject gradual increases or quiet speech continuing past the pause.
        if np.count_nonzero(p[cut:begin + 1] > 0.1 * soft) > 12:
            continue
        strong = _speech_level(p[cut:])
        if strong < 64 * soft:  # Require an 18 dB level difference.
            continue
        k = (n - cut - 1 if reverse else cut) * 160
        low = audio[k:] if reverse else audio[:k + 160]
        ceiling = max(float(low.max()), -float(low.min()))
        if ceiling <= 0:
            continue
        gain = min(24.0, (strong / soft) ** 0.5, 0.95 / ceiling)
        if gain < 4 or not _voiced(low):
            continue
        out = audio.copy()
        if reverse:
            out[k + 160:] *= gain
            ramp = (1.0, gain)
        else:
            out[:k] *= gain
            ramp = (gain, 1.0)
        out[k:k + 160] *= np.linspace(*ramp, 160, dtype=np.float32)
        return out
    return audio
