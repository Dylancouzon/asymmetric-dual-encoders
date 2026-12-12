"""Run with the same FastEmbed snapshot as screen.py. No weights or datasets."""
import unittest

import numpy as np

from contrast import gradients
from screen import exact


class ScreenTests(unittest.TestCase):
    def test_exact_and_ties(self):
        d = np.eye(1024)[:15]
        q = np.vstack([d[5],d[12],d[13]])
        hits,s = exact(q,d,[[5,0,2],[14],[0]])
        np.testing.assert_array_equal(np.flatnonzero(hits[0]),[0,1,3])
        np.testing.assert_allclose(s,[(1+1/np.log2(3)+1/np.log2(5))/(1+1/np.log2(3)+.5),
                                      0,1/np.log2(3)])

    def test_reject_missing_and_invalid_vectors(self):
        d = np.eye(1024)[:15]
        for q in [np.zeros((1,1024)),np.full((1,1024),np.nan),d[:2]]:
            with self.assertRaises(ValueError):
                exact(q,d,[[0]])

    def test_soft_gradient_matches_teacher(self):
        d = np.eye(7,dtype=np.float32)
        g = np.concatenate(list(gradients(d,0,d,d,batch=3)),axis=1)
        np.testing.assert_allclose(g[1],0,atol=1e-7)
        np.testing.assert_allclose(g[2].sum(1),0,atol=1e-6)


if __name__=="__main__":
    unittest.main()
