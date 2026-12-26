"""Synthetic algebra checks only, no optimizer, trajectories or simulator."""
import torch
import unittest
from t965_policy import make, export, digest
from actor_local_risk import local_risk_penalty, policy_location, frozen_coefficient

class Cost(torch.nn.Module):
    def forward(self, h, u):
        # Cross effect tests the steering as well as the drive derivative.
        return h[-1, 1] * .05 + .5 + .2*u[0] - .15*u[1] + .1*u[0]*u[1]

class StateOnly(torch.nn.Module):
    def forward(self, h, u):
        return h[-1, 1] + u.sum()*0.

class Disconnected(torch.nn.Module):
    def forward(self, h, u):
        return u[0].detach().clone().requires_grad_()

class Detached(torch.nn.Module):
    def forward(self, h, u):
        return u[0].detach()

class WrongShape(torch.nn.Module):
    def forward(self, h, u):
        return torch.ones(4,dtype=u.dtype)

class Link(unittest.TestCase):
    def setUp(self):
        self.actor=make(torch).eval()
        self.original=digest(export(self.actor))
        x=torch.linspace(.02,.93,3*3*120,dtype=torch.double).reshape(3,3,120)
        self.h=x
        self.mu=policy_location(self.actor,x).detach()
        self.sd=torch.tensor([[.4,.31],[.22,.13],[.32,.2]],dtype=torch.double)
        self.z=self.mu[:,None]+torch.randn((3,2,2),generator=torch.Generator().manual_seed(974),
                                              dtype=torch.double)*self.sd[:,None]
        u=self.z.tanh();self.u=u
        self.cost=(1-x[-1,:,1:2])*.05+.5+.2*u[:,:,0]-.15*u[:,:,1]+.1*u[:,:,0]*u[:,:,1]
        self.args=[self.actor,x,self.mu,self.z,self.sd,self.cost]

    def tearDown(self):
        self.assertEqual(digest(export(self.actor)),self.original)
        self.assertTrue(all(p.grad is None for p in self.actor.parameters()))

    def close(self, a,b):
        torch.testing.assert_close(a,b,atol=1e-12,rtol=0.)

    def test_exact_prediction_chain_and_actor_jacobian(self):
        result=local_risk_penalty(*self.args,Cost().eval())
        self.assertEqual(float(result.penalty.detach()),0.)
        self.assertFalse(result.location_gradient.requires_grad)
        u=self.u
        exact=torch.stack([.2+.1*u[:,:,1],-.15+.1*u[:,:,0]],-1)*(1-u.square())
        self.close(result.location_gradient,exact.mean(1))
        ps=tuple(self.actor.parameters())
        got=torch.autograd.grad(result.penalty,ps)
        mu=policy_location(self.actor,self.h)
        bounded=(mu[:,None,:]+(self.z-self.mu[:,None,:])).tanh()
        direct=(.2*bounded[:,:,0]-.15*bounded[:,:,1]+.1*bounded.prod(-1)).mean()
        expect=torch.autograd.grad(direct,ps)
        for g,e in zip(got,expect):
            self.assertGreater(g.norm().item(),0.)
            self.close(g,e)
        self.assertGreater(got[-1][0].item(),0.)
        self.assertLess(got[-1][1].item(),0.)

    def test_partial_prediction_adds_residual_and_chain(self):
        error=torch.tensor([[.1,-.25],[.26,.15],[-.02,.23]],dtype=self.z.dtype)
        ref=local_risk_penalty(*self.args,Cost().eval())
        result=local_risk_penalty(*self.args[:-1],self.cost+error,Cost().eval())
        diff=(self.z[:,0]-self.z[:,1])*(error[:,0]-error[:,1])[:,None]/(2*self.sd.square())
        self.close(result.location_gradient,ref.location_gradient+diff)

    def test_zero_control_and_swap(self):
        plain=local_risk_penalty(*self.args)
        a=local_risk_penalty(*self.args,StateOnly().eval())
        b=local_risk_penalty(self.actor,self.h,self.mu,self.z.flip(1),self.sd,self.cost.flip(1))
        self.close(a.location_gradient,plain.location_gradient)
        self.close(b.location_gradient,plain.location_gradient)
        self.close(a.mean_cost,self.cost.mean())

    def test_unused_columns_cannot_affect_result(self):
        h=self.h.clone();h[:,:,57:117]=1.e4;h[:,:,119]=-37.
        self.close(local_risk_penalty(*self.args,Cost().eval()).location_gradient,
                   local_risk_penalty(self.actor,h,*self.args[2:],Cost().eval()).location_gradient)

    def test_weight_endpoints_and_shrinkage(self):
        a=local_risk_penalty(*self.args)
        b=local_risk_penalty(*self.args,Cost().eval())
        for beta in (0.,.25,1.):
            g=local_risk_penalty(*self.args,Cost().eval(),cv_weight=beta)
            self.close(g.location_gradient,(1-beta)*a.location_gradient+beta*b.location_gradient)
        v=torch.tensor([[1.,2.],[3.,4.]],dtype=self.h.dtype)
        self.assertEqual(frozen_coefficient(v,-v),.5)
        self.assertEqual(frozen_coefficient(v,2*v),0.)
        self.assertEqual(frozen_coefficient(v,.5*v),1.)
        self.assertEqual(frozen_coefficient(v,v),0.)
        for k in [1.1,-.1,float('nan'),torch.tensor(1.)]:
            with self.assertRaises(ValueError):
                local_risk_penalty(*self.args,Cost().eval(),cv_weight=k)

    def test_off_policy_and_observation_contract(self):
        for i,value in [(2,self.mu+.001),(3,self.z.clone().requires_grad_()),(4,0*self.sd),
                        (5,self.cost*float('nan')),(1,self.h[1:])]:
            args=list(self.args);args[i]=value
            with self.assertRaises(ValueError):
                local_risk_penalty(*args)
        for net in [Cost(),torch.nn.Linear(2,1).double().eval(),WrongShape().eval(),
                    Detached().eval(),Disconnected().eval()]:
            with self.assertRaises(ValueError):
                local_risk_penalty(*self.args,net)

if __name__=='__main__':unittest.main(verbosity=2)

