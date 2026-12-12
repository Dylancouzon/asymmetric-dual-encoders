"""No data or checkpoints. Compare analytic gradients with PyTorch autograd."""
import unittest
import numpy as np
import torch
from scipy.sparse import csr_matrix

from selective import TEMP, gradient, masks


class SelectiveTests(unittest.TestCase):
    def test_gradient(self):
        rng = np.random.default_rng(13)
        x = np.sqrt(rng.integers(0,4,size=(4,9)))
        w = rng.normal(size=(9,7))
        idx = np.array([0,0,1,1,2,3])
        d = rng.normal(size=(len(idx),7))
        z = np.array([-1,-2,2,3,-1,2.])
        t = np.array([1,-1,-3,1,3,1.])
        arms = masks(z,t)
        np.testing.assert_array_equal(arms["selective"][0],[1,0,0,0,1,0])
        np.testing.assert_array_equal(arms["replay"][0],arms["selective"][0])
        self.assertEqual(arms["random"][0].sum(),2)
        for name,(mask,target) in arms.items():
            weights = torch.tensor(w,requires_grad=True)
            q = torch.nn.functional.normalize(torch.tensor(x)@weights,dim=1)
            score = (q[idx]*torch.tensor(d)).sum(1)/TEMP
            bce = torch.nn.functional.binary_cross_entropy_with_logits
            loss = bce(score,torch.ones_like(score))
            loss += (torch.tensor(mask)*bce(score,torch.tensor(target),reduction="none")).mean()
            loss.backward()
            g = gradient(csr_matrix(x),w,idx,d,mask,target)
            np.testing.assert_allclose(g,weights.grad.numpy(),rtol=1e-8,atol=1e-10,err_msg=name)


if __name__=="__main__":
    unittest.main()
