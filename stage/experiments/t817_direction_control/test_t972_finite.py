"""Numerical regression at the 512-step oracle. Synthetic test only."""
import numpy as np
import t972_learning as learn
def test():
    x=np.linspace(-1,1,128).reshape(-1,1)
    k,_=learn.kernel(x)
    y=np.tile([[.10, .0, .0, .10],[.0,.1,.1,.0]],(64,1))
    z=(y-.05)/.05;z-=z.mean(0)
    b=np.linalg.solve(k+.1*np.eye(128),z)
    model,p,h=learn.train(k,y,False,lambda:None,True)
    a=np.array(model['coef'])
    assert np.max(abs(a-b))>1.e-10
    rates=np.geomspace(.25,.001,512)
    finite=(1-np.prod(1-rates))*b
    err=learn.CHECKS[-1]['max_iteration_error']
    np.testing.assert_allclose(a,finite,rtol=0.,atol=1.e-10)
    assert err<1.e-10
    ref,forecast,trace=learn.train(k,y,False,lambda:None,False)
    np.testing.assert_allclose(p,forecast,atol=1.e-10,rtol=0)
    np.testing.assert_allclose(trace,h,atol=1.e-10,rtol=0)
    return dict(max_finite_error=err,max_limit_error=float(np.max(abs(a-b))),passed=True)
if __name__=='__main__':print(test())
