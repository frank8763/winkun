"""Synthetic algebra checks only. No learned model or recorded trajectory."""
import unittest
import torch
from feasible_action_ranking import feasible_action_ranking as loss

class RankingChecks(unittest.TestCase):
    def setUp(self):
        self.f=torch.tensor([[True,True,False,False],[False,False,True,False],[False]*4])
        self.x=torch.tensor([[.4,.15,-1.,-.4],[-.3,-.2,.9,.0],[.6,.2,-.4,-.9]],dtype=torch.float64)
    def test_hard_negative_and_safe_action(self):
        x=self.x.clone().requires_grad_()
        l=loss(x,self.f,.1)
        self.assertAlmostEqual(float(l.detach()),.15)
        g,=torch.autograd.grad(l,(x,))
        expected=torch.zeros_like(x);expected[0,0]=-.5;expected[2,0]=.5
        torch.testing.assert_close(g,expected)
        self.assertTrue(torch.autograd.gradcheck(lambda z:loss(z,self.f,.1),x))
    def test_permutation(self):
        j=[2,0,3,1]
        torch.testing.assert_close(loss(self.x,self.f,.1),loss(self.x.flip(0)[:,j],self.f.flip(0)[:,j],.1))
    def test_separation_and_cutoff(self):
        x=self.x.clone();x[2,0]=-.1
        self.assertEqual(float(loss(x,self.f,.1)),0)
        x[self.f]=-1.;x[~self.f]=-2.
        self.assertAlmostEqual(float(loss(x,self.f,.1)),1.1)
    def test_missing_or_degenerate_labels(self):
        for mask in [torch.ones_like(self.f),torch.zeros_like(self.f),self.f.float(),self.f[:1]]:
            with self.assertRaises(ValueError):loss(self.x,mask,.1)
        with self.assertRaises(ValueError):loss(self.x*float('nan'),self.f,.1)
        with self.assertRaises(ValueError):loss(self.x,self.f,0)
    def test_ties_share_gradient(self):
        x=self.x.clone();x[2,1]=x[2,0];x[0,1]=x[0,0];x.requires_grad_()
        g,=torch.autograd.grad(loss(x,self.f,.1),(x,))
        torch.testing.assert_close(g[0,:2],torch.full_like(g[0,:2],-.25))
        torch.testing.assert_close(g[2,:2],torch.full_like(g[2,:2],.25))
if __name__=='__main__':unittest.main(verbosity=2)
