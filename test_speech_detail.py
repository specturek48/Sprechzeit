import unittest
from speech_detail import markers


class MarkerTests(unittest.TestCase):
    def test_phrase_and_filler(self):
        words = [
            ["Wir", 0, 0.2],
            ["können,", 0.2, 0.7],
            ["wir", 0.8, 1],
            ["können", 1, 1.3],
            ["ähm", 1.3, 1.5],
        ]
        events = markers(words)
        self.assertEqual([e["kind"] for e in events], ["Repeat", "Filler"])
        self.assertEqual(events[0]["end"], 1.3)

    def test_correction_is_only_a_hint(self):
        self.assertEqual(
            markers([["Freitag,", 0, 1], ["nein", 1, 2], ["Samstag", 2, 3]])[0]["kind"],
            "Possible correction",
        )

    def test_unrelated_words(self):
        self.assertEqual(markers([["Ein", 0, 1], ["Abend", 1, 2]]), [])
