"""Check the optimized listwise update against explicit cross entropy."""
import unittest
import numpy as np
from scipy.sparse import csr_matrix
import torch

from listwise import TEMP, gradient


class ListTests(unittest.TestCase):
    def test_gradients(self):
        torch.manual_seed(27)
        w = torch.randn(9,7,dtype=torch.float64,requires_grad=True)
        x = torch.rand(6,9,dtype=torch.float64)
        d = torch.randn(4,7,dtype=torch.float64)
        labels = torch.arange(6)%4
        teacher = torch.softmax(torch.randn(6,4,dtype=torch.float64),dim=-1)
        scores = torch.nn.functional.normalize(x@w,dim=1)@d.T/TEMP
        hard = torch.nn.functional.cross_entropy(scores,labels,reduction="none")
        soft = torch.nn.functional.cross_entropy(scores,teacher,reduction="none")
        mask = torch.tensor([0,1,0,0,1,1])
        yes = torch.ones_like(mask)
        no = torch.zeros_like(mask)
        for h,s in [(yes,no),(yes,mask),(yes,yes),(yes+mask,no),(no,yes)]:
            loss = (hard*h+soft*s).mean()
            reference = torch.autograd.grad(loss,w,retain_graph=True)[0]
            actual = gradient(csr_matrix(x.numpy()),w.detach().numpy(),d.numpy(),
                              d[labels].numpy(),(teacher@d).numpy(),h.numpy(),s.numpy())
            np.testing.assert_allclose(reference.numpy(),actual,atol=1e-10,rtol=1e-8)


if __name__=="__main__":
    unittest.main()
