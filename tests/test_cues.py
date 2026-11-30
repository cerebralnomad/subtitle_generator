"""Run with: python -m unittest discover tests"""

import unittest
from dataclasses import dataclass

from subgen.cues import CueOptions, finalize, group_words, wrap


@dataclass
class W:
    start: float
    end: float
    word: str


def words(*items):
    return [W(s, e, t) for s, e, t in items]


class CueTests(unittest.TestCase):
    opts = CueOptions()

    def test_cue_starts_at_first_word_not_previous_end(self):
        cues = group_words(words((10.0, 10.5, " Hello."), (14.0, 14.4, " Any"), (14.4, 14.9, " news?")), self.opts)
        self.assertEqual([c.text for c in cues], ["Hello.", "Any news?"])
        self.assertAlmostEqual(cues[1].start, 14.0)

    def test_linger_does_not_bridge_long_silence(self):
        subs = finalize(group_words(words((1.0, 1.5, " Hi."), (40.0, 40.5, " Later.")), self.opts), self.opts)
        self.assertLess(subs[0].end.total_seconds(), 3.0)
        self.assertAlmostEqual(subs[1].start.total_seconds(), 40.0)

    def test_stretched_first_word_is_clamped(self):
        cues = group_words(words((5.0, 20.0, " Well,"), (20.0, 20.5, " yes.")), self.opts)
        self.assertAlmostEqual(cues[0].start, 18.0)

    def test_long_speech_is_capped(self):
        ws = [W(i * 0.4, i * 0.4 + 0.35, " word") for i in range(60)]
        cues = group_words(ws, self.opts)
        self.assertTrue(all(c.end - c.start <= self.opts.max_duration for c in cues))
        self.assertTrue(all(len(c.text) <= self.opts.max_chars for c in cues))

    def test_no_overlap(self):
        subs = finalize(group_words(words((0, 0.2, " A."), (1.0, 1.4, " B.")), self.opts), self.opts)
        self.assertLessEqual(subs[0].end, subs[1].start)

    def test_drops_loops_and_punctuation(self):
        ws = words((0, 1, " ..."), (2, 3, " I want to search the city."),
                   (4, 5, " I want to search the city."), (6, 6.5, " Hey!"), (7, 7.5, " Hey!"))
        cues = []
        for w in ws:  # one cue per word, as if each were its own segment
            cues += group_words([w], self.opts)
        texts = [s.content for s in finalize(cues, self.opts)]
        self.assertEqual(texts, ["I want to search the city.", "Hey!", "Hey!"])

    def test_wrap(self):
        self.assertEqual(wrap("short", 42), "short")
        lines = wrap("We were running, and then there was, like, this strange green schmutz,", 42).split("\n")
        self.assertEqual(len(lines), 2)


if __name__ == "__main__":
    unittest.main()
