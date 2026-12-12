"""Synthetic checks for context models. Use the M24 FastEmbed environment."""
import tempfile
import unittest
from pathlib import Path
import numpy as np

import dict_inputs
import dict_worker
import marginal
import role_fit
import role_inputs
import sketch


class Checks(unittest.TestCase):
    def test_group_identity(self):
        cont = [False,True,False,False,True,True]
        row = [101,1,2,3,4,5,2,102]
        groups = dict_inputs.split(row,cont)
        self.assertEqual(groups,[(1,),(2,),(3,4,5),(2,)])
        self.assertEqual(sum(groups,()),tuple(row[1:-1]))

    def test_key_order_and_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"keys.npz"
            for final in (1,2):
                np.savez(p,ids=[42,3,15],ptr=[0,2,3],pairs=np.array([[0,final]]))
                job = dict(keys=dict_worker.sha(p),words=2,n=1)
                if final==1:
                    self.assertEqual(dict_worker.load_keys(p,job)[0],[(42,3),(15,)])
                else:
                    with self.assertRaises(ValueError):
                        dict_worker.load_keys(p,job)

    def test_sparse_vs_direct(self):
        rng = np.random.default_rng(20261211)
        dims = np.argsort(rng.random((98,128)),axis=1)[:,:8]
        values = rng.normal(size=(98,8)).astype("f")
        markers = list(range(32))
        rows = [[],[0,1,32],list(range(32)),[40,0,40,0,40],[1,2,89,42,14]]
        rows.extend(rng.integers(0,98,size=i).tolist() for i in range(1,25))
        sparse = role_inputs.sparse(rows,markers,dims,values).toarray()
        direct = np.stack([role_inputs.direct(row,markers,dims,values) for row in rows])
        np.testing.assert_allclose(sparse,direct,atol=1.e-6)

    def test_nested_ridge(self):
        role_fit.check()

    def test_explicit_tensor(self):
        sketch.check()

    def test_crossed_objective(self):
        marginal.check()

    def test_role_equality_and_zero_support(self):
        p = np.array([[0,0],[1,0],[0,1],[1,1]])
        code = np.array([[1,3],[2,4],[2,4],[3,5]],dtype="i1")
        effects,bias,loss = marginal.fit(p,3,code,np.ones(4,"f"))
        self.assertTrue(np.all(np.diff(loss)<1.e-5))
        for a in effects:
            np.testing.assert_array_equal(a[2],0)
        np.testing.assert_allclose(effects[0],effects[1],atol=1.e-5)
        np.testing.assert_allclose(bias,[2,4],atol=1.e-5)


if __name__=="__main__":
    unittest.main()
