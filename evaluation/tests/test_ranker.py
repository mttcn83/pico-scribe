"""Check speech retention with synthetic beams and no ranking index."""

import unittest

from runtime.ranker import Ranker, _keep_spoken


class SpokenSpan(unittest.TestCase):
    def test_single_omission_at_either_end_or_in_the_middle(self):
        first = ("SEND", "THE", "RED", "BOX")
        for selected in (first[1:], first[:-1], ("SEND", "BOX")):
            with self.subTest(selected=selected):
                self.assertTrue(_keep_spoken(first, selected, {first: [1.0], selected: [0.8]}))

    def test_ordinary_omission_requires_stronger_pooled_support(self):
        first, selected = ("SEND", "THE", "BOX"), ("SEND", "BOX")
        for mass in (1.0, 1.5):
            with self.subTest(mass=mass):
                self.assertFalse(_keep_spoken(first, selected, {first: [1.0], selected: [mass]}))

    def test_unrelated_edits_are_not_a_single_omission(self):
        first = ("SEND", "THE", "RED", "BOX")
        for selected in (("THE", "BOX"), ("SEND", "BLUE", "BOX"), first + ("NOW",), ()):
            with self.subTest(selected=selected):
                self.assertFalse(_keep_spoken(first, selected, {first: [1.0], selected: [0.8]}))


class _PreferText(Ranker):
    """Give one wording a decisive language prior while keeping real beam pooling."""

    def __init__(self, preferred):
        self.c = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        self.preferred = preferred

    def _prior(self, words):
        return 10.0 if words == self.preferred else 0.0


class CandidateChoice(unittest.TestCase):
    def setUp(self):
        self.ranker = _PreferText(("TAKE", "NOTES"))
        self.short = ("Take notes.", -0.11, 4)
        self.variant = ("take NOTES!", -0.12, 4)

    def test_case_and_punctuation_variants_pool_their_support(self):
        first = ("Take blue notes.", -0.10, 5)
        self.assertEqual(self.ranker.choose([first, self.short]), first[0])
        self.assertEqual(self.ranker.choose([first, self.short, self.variant]), self.short[0])

    def test_spoken_words_survive_even_when_shorter_variants_outvote_them(self):
        for text in ("Um, take notes.", "Take, take notes.", "Gonna take notes."):
            with self.subTest(text=text):
                options = [(text, -0.10, 5), self.short, self.variant]
                self.assertEqual(self.ranker.choose(options), text)

    def test_same_length_correction_with_a_filler_is_allowed(self):
        first = ("Um, take boats.", -0.10, 5)
        corrected = ("Um, take notes.", -0.11, 5)
        ranker = _PreferText(("UM", "TAKE", "NOTES"))
        self.assertEqual(ranker.choose([first, corrected]), corrected[0])
