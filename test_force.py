import unittest

from force.moment_arm import estimate


class ForceTest(unittest.TestCase):
    def test_onset_units_and_reset(self):
        samples = [(False, None, None), (True, 0.01, 50), (True, 0.005, 50),
                   (False, None, None), (True, 0.003, 40)]
        for value, expected in zip(list(estimate(samples)), [0, 0, 0.1, 0, 0], strict=True):
            self.assertAlmostEqual(value, expected)

    def test_invalid_arm(self):
        with self.assertRaises(ValueError):
            list(estimate([(True, 0.01, 0)]))
