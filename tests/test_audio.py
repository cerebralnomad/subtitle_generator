"""Run with: python -m unittest discover tests"""

import unittest

import numpy as np

from subgen.core import AudioTrack, _lang_code, _mix_to_mono, choose_track


def track(i, lang, title=""):
    return AudioTrack(index=i, codec="eac3", channels=6, language=lang, title=title)


class TrackChoiceTests(unittest.TestCase):
    tracks = [
        track(0, "fr", "Dolby Digital 5.1 VFF"),
        track(1, "fr", "Dolby Digital 5.1 VFF AD"),
        track(2, "en", "Dolby Digital 5.1 ENG"),
        track(3, "en", "Director's Commentary"),
    ]

    def test_picks_wanted_language(self):
        self.assertEqual(choose_track(self.tracks, "en").index, 2)
        self.assertEqual(choose_track(self.tracks, "fr").index, 0)

    def test_skips_audio_description_and_commentary(self):
        self.assertTrue(self.tracks[1].secondary)
        self.assertTrue(self.tracks[3].secondary)
        self.assertFalse(self.tracks[2].secondary)

    def test_falls_back_to_first_main_track(self):
        self.assertEqual(choose_track(self.tracks, "de").index, 0)
        self.assertEqual(choose_track(self.tracks, None).index, 0)

    def test_language_codes(self):
        self.assertEqual(_lang_code("eng"), "en")
        self.assertEqual(_lang_code("ger"), "de")
        self.assertIsNone(_lang_code("und"))
        self.assertIsNone(_lang_code(None))


class MixTests(unittest.TestCase):
    names = ["FL", "FR", "FC", "LFE", "BL", "BR"]

    def planes(self):
        p = np.zeros((6, 4), dtype=np.float32)
        p[2] = 1.0  # dialogue in the centre
        p[0] = p[1] = 0.5  # music in the front pair
        p[3] = 9.0  # loud LFE should never leak in
        return p

    def test_auto_favours_centre(self):
        np.testing.assert_allclose(_mix_to_mono(self.planes(), self.names, "auto"), 1.3)

    def test_center_only(self):
        np.testing.assert_allclose(_mix_to_mono(self.planes(), self.names, "center"), 1.0)

    def test_mix_excludes_lfe(self):
        np.testing.assert_allclose(_mix_to_mono(self.planes(), self.names, "mix"), 0.4)

    def test_stereo_is_plain_average(self):
        p = np.array([[1.0, 1.0], [0.0, 0.0]], dtype=np.float32)
        np.testing.assert_allclose(_mix_to_mono(p, ["FL", "FR"], "auto"), 0.5)


if __name__ == "__main__":
    unittest.main()
