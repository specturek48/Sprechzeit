import unittest

import numpy as np

from delivery import timing


class PauseTests(unittest.TestCase):
    def measure(self, frames):
        levels = np.array(frames, dtype=float)
        return timing(levels, len(levels) / 50)

    def test_exclude_leading_and_trailing_silence(self):
        result = self.measure([0] * 100 + [900] * 50 + [0] * 150)
        self.assertEqual((result["start"], result["end"], result["gaps"]), (2, 3, []))

    def test_boundaries_and_isolated_click(self):
        frames = (
            [800] * 50
            + [0] * 29
            + [800] * 21
            + [0] * 30
            + [800] * 20
            + [0] * 100
            + [800] * 50
        )
        frames[200] = 4000
        self.assertEqual(self.measure(frames)["gaps"], [[2, 2.6], [3, 5]])

    def test_low_background_noise(self):
        result = self.measure([1000] * 100 + [85] * 55 + [850] * 100)
        self.assertEqual(result["gaps"], [[2, 3.1]])

    def test_no_voice(self):
        self.assertIsNone(self.measure([0] * 200))
