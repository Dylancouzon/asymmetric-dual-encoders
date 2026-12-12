"""Synthetic checks for the open development branches, without loading fitted weights."""
import unittest
import numpy as np

from order_probe import reorder
from project import design
from ranking import check,features
from breadth import hadamard


class Breadth(unittest.TestCase):
    def test_gradients(self):
        self.assertLess(max(check().values()),1.e-8)

    def test_transform(self):
        x = np.random.default_rng(1).normal(size=(5,1024))
        np.testing.assert_allclose(hadamard(hadamard(x)),x,atol=1.e-12)

    def test_order(self):
        rank = [3,2,1,0]
        self.assertEqual(reorder([1,2,3],rank,[False,False,True,False],True),[3,1,2])
        self.assertEqual(reorder([1,2,3],rank,[False,False,True,False],False),[3,2,1])

    def test_design(self):
        bags = [[101,3,4,3,102],[101,4,3,102],[101,3,4,102],[101,102]]
        x,p = design(bags)
        np.testing.assert_allclose(x[0,3],np.sqrt(2))
        np.testing.assert_allclose(p[0].toarray(),0.)
        np.testing.assert_allclose(p[1].toarray(),-p[2].toarray())
        np.testing.assert_allclose(p[3].toarray(),0.)
        a = features(bags,np.arange(5))
        self.assertEqual(a[1,4*66+3],1)
        self.assertEqual(a[2,4*66+3],0)


if __name__=="__main__":
    unittest.main()
