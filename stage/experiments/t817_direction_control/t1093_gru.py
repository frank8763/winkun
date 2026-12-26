"""Independent deterministic double-precision forward pass."""
import numpy as np
def step(state,h,x):
    w={k:np.asarray(a) for k,a in state.items()}
    y=np.r_[1-x[:48],x[48:57],x[117:119]]
    v=np.tanh(w['encoder.0.weight']@y+w['encoder.0.bias'])
    ir,iz,inn=np.split(w['memory.weight_ih']@v+w['memory.bias_ih'],3)
    hr,hz,hn=np.split(w['memory.weight_hh']@h+w['memory.bias_hh'],3)
    r=1/(1+np.exp(-ir-hr))
    z=1/(1+np.exp(-iz-hz))
    h=z*h+(1-z)*np.tanh(inn+r*hn)
    return h,np.tanh(w['head.weight']@h+w['head.bias'])
