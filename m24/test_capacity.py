"""Check the teacher projection geometry and ordering path with synthetic inputs."""
import unittest
import numpy as np
from scipy.optimize import nnls
from capacity import probe,normalized
from directions import keys


class CapacityTests(unittest.TestCase):
    def test_projection(self):
        rng = np.random.default_rng(167)
        w = rng.normal(size=(12,64))
        for _ in range(50):
            bag = rng.integers(0,12,8)
            t = normalized(rng.normal(size=64))
            z,n,s,r25,r50,r100,target = probe(bag,t,w)
            a = w[np.unique(bag)].T
            projection = a@np.linalg.pinv(a)@t
            np.testing.assert_allclose(s,normalized(projection),atol=1e-10)
            fit = a@nnls(a,t)[0]
            if np.linalg.norm(fit)<1e-9:
                self.assertTrue(np.max(a.T@t)<=1e-10)
                np.testing.assert_allclose(n,z)
            else:
                np.testing.assert_allclose(n,normalized(fit),atol=1e-10)
            np.testing.assert_allclose(z,normalized(a@np.sqrt(np.unique(bag,return_counts=True)[1])),atol=1e-10)
            np.testing.assert_allclose(r25,normalized(z+.25*(t-projection)),atol=1e-10)

    def test_order(self):
        ids = [[0,1,2,3,4],[0,3,2,1,4]]
        codes = np.zeros((5,128),dtype="i1")
        codes[1,64:] = 2
        codes[3,64:] = -2
        u,v = keys(ids,codes,False)
        np.testing.assert_array_equal(u,v)
        u,v = keys(ids,codes,True)
        np.testing.assert_array_equal(u[:16],v[:16])
        self.assertTrue((u[16:]!=v[16:]).all())


if __name__=="__main__":
    unittest.main()
