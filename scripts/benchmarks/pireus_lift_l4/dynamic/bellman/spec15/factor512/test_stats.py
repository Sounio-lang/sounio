import unittest
import numpy as np
from paired import tails
from report import es99, ar


class Stats(unittest.TestCase):
    def test_tail(self):
        self.assertEqual(es99(np.arange(150)),(149+148/2)/1.5)
        self.assertEqual(es99(np.zeros(101)),0)
        self.assertEqual(es99(np.ones(2)),1)

    def test_panel_multiplicity(self):
        rng=np.random.default_rng(800)
        groups=rng.integers(0,12,size=4000)
        weights=rng.multinomial(12,np.full(12,1/12),size=40)
        for v in [rng.integers(-5,12,size=len(groups)),rng.normal(size=len(groups))]:
            expected=[es99(np.repeat(v,w[groups])) for w in weights]
            actual=tails(v,groups,weights,weights@np.bincount(groups))
            np.testing.assert_allclose(actual,expected)

    def test_rounding(self):
        np.testing.assert_array_equal(ar(1,np.array([-24,-8,-7,7,8,24])),[-2,-1,0,0,1,2])


if __name__=='__main__':
    unittest.main()
