import unittest

import numpy as np
from paired import tails
from report import es99, verify


class Audit(unittest.TestCase):
    def test_signed_fractional_es(self):
        self.assertEqual(es99(np.arange(-150,0)), -4/3)
        self.assertEqual(es99(np.zeros(99)),0)
        rng=np.random.default_rng(1020)
        groups=rng.integers(0,12,size=2500)
        w=rng.multinomial(12,np.full(12,1/12),size=40)
        v=rng.integers(-5,12,size=len(groups))
        expected=[es99(np.repeat(v,s[groups])) for s in w]
        np.testing.assert_allclose(tails(v,groups,w,w@np.bincount(groups)),expected)

    def test_strict_budget_and_nesting(self):
        x=np.zeros((512,53),dtype=int)
        x[:,0]=np.arange(1020,1532)
        x[:,[8,47]]=100
        x[:,41]=110
        d=np.zeros((512,12,10),dtype=int)
        d[:,0,3]=100
        d[:,0,5]=10
        d[:,:,6]=10
        d[:,1:,3]=110
        d[:,1:,7]=1
        for i in range(2,12):
            k=1<<((i-2)%5)
            d[:,i,8:10]=k*10
        verify(x,d)
        d[:,2,8]=11
        with self.assertRaises(AssertionError):
            verify(x,d)
        d[:,2,2]=16
        d[:,2,3]=90
        d[:,2,7]=-1
        verify(x,d)
        d[:,2,3]=89
        with self.assertRaises(AssertionError):
            verify(x,d)


if __name__=='__main__':
    unittest.main()
