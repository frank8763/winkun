"""Causal transition tests. No simulator, learned fit or benchmark traces."""
import numpy as np
from t950_tracking import Memory
from t955_policy import Gate, corner_gap, combine

def check():
    x=np.ones(120); x[51:53]=0.
    mem=Memory()
    gate=Gate()
    assert corner_gap(x)>1
    for k in range(5):
        mem.k=k
        mem.associate(k,[(np.array([-.12,1.76-.04*k]),.23)],[],np.zeros(2))
        assert not gate.read(mem,x,-1.)[1]
    for k in range(5,11):
        mem.k=k
        mem.associate(k,[],[],np.zeros(2))
        pulse,ramp,room=gate.read(mem,x,-1.)
        assert ramp==k-4 and not pulse and room>.12
        assert combine('B',-1.,pulse,ramp)>-1.
        assert combine('A',-1.,pulse,ramp)==-1.
    assert abs(combine('B',-1.,False,6)-.35)<1e-10
    mem.k=11
    assert gate.read(mem,x,-1.)[1]==0
    for blocked in (True,False):
        gate=Gate();mem=Memory()
        for k in range(5):
            mem.k=k
            mem.associate(k,[(np.array([-.12,1.76-.04*k]),.23)],[],np.zeros(2))
            gate.read(mem,x,-1.)
        mem.k=5
        if blocked:x[24]=.02
        assert bool(gate.read(mem,x,-1.)[1])!=blocked
        x[24]=1.
        mem.k=6
        mem.associate(6,[(np.array([-.12,1.52]),.23)],[],np.zeros(2))
        assert gate.read(mem,x,-1.)[1]==0
    gate=Gate();mem=Memory()
    x[30]=.034
    assert corner_gap(x)<.06
    for k in range(9):
        mem.k=k
        assert gate.read(mem,x,.48)[0]==(3<=k<7)
    assert combine('A',.48,True,0)==1. and combine('C',.48,True,0)==.74
    return dict(single_rear=True,clearance_veto=True,reappearance=True,expiry=True,pulse=True)
if __name__=='__main__':print(check())
