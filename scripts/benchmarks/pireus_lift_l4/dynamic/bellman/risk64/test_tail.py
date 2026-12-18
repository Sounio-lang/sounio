"""Cross-check the weighted bootstrap tail against explicit replication."""
import unittest

import numpy as np

from analyze import es95, tail_plan


class TailTest(unittest.TestCase):
    def test_fractional_mass_and_ties(self):
        rng = np.random.default_rng(41811)
        for size in (1, 19, 20, 21, 115, 2749):
            for values in (np.zeros(size), rng.integers(0, 80, size).astype(float)):
                weights = rng.integers(0, 4, size=(10, size))
                weights[:, 0] += 1
                actual = es95(tail_plan(values), weights, weights.sum(axis=1))
                expected = []
                for w in weights:
                    expanded = np.sort(np.repeat(values, w))[::-1]
                    n = len(expanded)
                    full, remainder = divmod(n, 20)
                    expected.append((20*expanded[:full].sum() + remainder*expanded[full])/n)
                np.testing.assert_allclose(actual, expected, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
