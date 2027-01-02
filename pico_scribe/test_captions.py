"""Exercise local media decoding and subtitle output without downloading weights."""
import errno
from io import StringIO
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from . import captions, media
from .captions import Segment


class CaptionsTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / "two phrases.wav"
        self.asr = Mock()
        self.asr.transcribe_pcm.return_value = "one\n  two"
        self.samples = np.tile(np.repeat([0., .25], 16000), 2)
        sf.write(self.path, self.samples, 16000)

    def test_real_offsets_repeat_and_silence(self):
        self.assertEqual(list(captions.segments(self.asr, self.path)), [
            Segment(880, 2120, "one two"), Segment(2880, 4000, "one two")])
        self.assertEqual(self.asr.transcribe_pcm.call_count, 2)
        sf.write(self.path, np.zeros(16000), 16000)
        self.assertEqual(list(captions.segments(self.asr, self.path)), [])
        self.assertEqual(self.asr.transcribe_pcm.call_count, 2)

    def test_clock_across_resampled_stereo_blocks(self):
        audio = np.zeros((74 * 44100, 2), dtype=np.float32)
        for t in [1, 44, 72]:
            audio[t * 44100:(t + 1) * 44100, 0] = 0.2
        sf.write(self.path, audio, 44100)
        cues = list(captions.segments(self.asr, self.path))
        self.assertEqual(len(cues), 3)
        for t, cue in zip([1, 44, 72], cues, strict=True):
            self.assertAlmostEqual(cue.start_ms, t * 1000 - 120, delta=25)
            self.assertAlmostEqual(cue.end_ms, t * 1000 + 1120, delta=25)

    def test_continuous_speech(self):
        for length in (128001, 144640, 559999, 560000):
            cuts = list(captions._regions(np.ones(length, dtype=np.float32)))
            self.assertEqual(cuts[0][0], 0)
            self.assertEqual(cuts[-1][1], length)
            self.assertTrue(all(0 < b-a <= 128000 for a, b in cuts))
            self.assertEqual([a for a, _ in cuts[1:]], [b for _, b in cuts[:-1]])
        with self.assertRaises(ValueError):
            list(captions._regions(np.array([float("nan")])))

    def test_formats_and_escaping(self):
        for kind, expected in [
            ("srt", "1\n00:59:59,999 --> 01:00:00,012\nA &amp; B &lt;3\n\n"),
            ("vtt", "WEBVTT\n\n00:59:59.999 --> 01:00:00.012\nA &amp; B &lt;3\n\n"),
        ]:
            out = StringIO()
            captions.write([Segment(3599999, 3600012, "A & B <3")], out, kind)
            self.assertEqual(out.getvalue(), expected)
        out = StringIO()
        captions.write([], out, "json")
        self.assertEqual(json.loads(out.getvalue()), [])

    def test_exclusive_save_and_decode_failure(self):
        def broken():
            yield Segment(1, 5, "short")
            raise ValueError("bad recording")

        with self.assertRaisesRegex(ValueError, "bad recording"):
            captions.save(self.path, broken(), "srt")
        self.assertEqual(list(self.root.iterdir()), [self.path])
        first = captions.save(self.path, [Segment(0, 5, "café")], "json")
        second = captions.save(self.path, [], "json")
        self.assertEqual(json.loads(first.read_text(encoding="utf8"))[0]["text"], "café")
        self.assertEqual(second.name, "two phrases.nano-2.json")
        with self.assertRaises(ValueError):
            captions.write([Segment(4, 7, "a"), Segment(6, 9, "b")], StringIO(), "srt")

    def test_volume_without_links(self):
        with patch("os.link", side_effect=OSError(errno.ENOTSUP, "unsupported")):
            first = captions.save(self.path, [], "vtt")
            second = captions.save(self.path, [], "vtt")
        self.assertNotEqual(first, second)
        self.assertEqual(first.read_bytes(), b"WEBVTT\n\n")

    def test_missing_dependencies_and_remote_input(self):
        video = self.root / "bad.mp4"
        video.touch()
        with patch("shutil.which", return_value=None):
            with self.assertRaisesRegex(ValueError, "Install FFmpeg"):
                list(media.audio_chunks(video))
        with self.assertRaisesRegex(ValueError, "local"):
            list(media.audio_chunks("https://example.invalid/talk.mp4"))

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg unavailable")
    def test_media_with_spaces_and_invalid_container(self):
        video = self.root / "- memo & 1.m4a"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(self.path),
                        "-c:a", "aac", str(video)], check=True)
        cues = list(captions.segments(self.asr, video))
        self.assertEqual(len(cues), 2)
        self.assertAlmostEqual(cues[1].start_ms, 2880, delta=40)
        video.write_bytes(b"invalid")
        with self.assertRaisesRegex(ValueError, "decode"):
            list(media.audio_chunks(video))
