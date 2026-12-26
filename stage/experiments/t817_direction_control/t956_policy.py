"""T956: a causal residual readout. Environment fields are absent from the action path."""
import math
import numpy as np
import t952_policy as parent
from t917_risk import UV

SIGMA = .52
DIM = 8

def clip(x):
    return min(1., max(0., float(x)))

class Context:
    def __init__(self):
        self.wall = 0.
        self.history = []

    def read(self, x, mem):
        k = mem.k
        assert k == len(self.history)
        rays = 6*x[:48].astype(float)
        if not k:
            self.wall = clip((.62-min(rays[8:40]))/.15)
        # Side proximity near the front axle, not only the chassis corner.
        xy = UV*rays[:,None]+[.48,0.]
        lateral = np.abs(xy[:,1])
        edge = np.hypot(np.maximum(0.,np.abs(xy[:,0]-.32)-.12),np.maximum(0.,lateral-.30))
        j = int(np.argmin(edge))
        strength = self.wall * clip((.38-edge[j])/.23)
        flank = clip((.55-xy[j,0])/.18)
        sign = -math.copysign(1.,xy[j,1])
        # Keep front and rear evidence separate when their times do not overlap.
        co,si=math.cos(mem.yaw),math.sin(mem.yaw)
        rot=np.array([[co,si],[-si,co]])
        front=rear=fside=rside=0.
        for a in mem.tracks:
            if a.hits<3 or mem.k-a.k>20:continue
            dx,dy=a.at(k)@rot.T+10*x[51:53].astype(float)
            vx,vy=a.vel@rot.T
            if not .045<abs(vy)<.36 or abs(vx)>.14 or dy*vy>=0:continue
            tau=max(0.,(abs(dy)-a.r-.305-parent.padding(a,k))/abs(vy))
            ahead=dx+vx*tau
            w=clip((11.-tau)/6.)*clip((2.8-abs(dy))/.8)
            f=w*clip((2.5-ahead)/1.15)*clip((ahead-.25)/.42)
            r=w*clip((ahead+1.05)/.42)*clip((.85-ahead)/.48)
            if f>front:front,fside=f,-math.copysign(1.,dy)
            if r>rear:rear,rside=r,-math.copysign(1.,dy)
        # Two outputs, each with four features. No running optimization or task id.
        v=np.array([strength*(1.-flank),strength*flank,front,rear,
                    sign*strength*(1.-flank),sign*strength*flank,front*fside,rear*rside])
        self.history.append(v)
        return v

def apply(u,features,weights):
    if not np.any(weights) or not np.any(features):return u.copy()
    z=(np.asarray(weights)*features).reshape(2,4).sum(1)
    return np.clip(u+np.tanh(z)*[1.35,1.05],-1,1).astype('f4')

def make(L,theta,gain,weights):
    q=parent.make(L,theta,gain)
    before=q.location
    reset=q.reset_noise
    w=np.asarray(weights,dtype=float)
    assert w.shape==(DIM,) and np.isfinite(w).all()
    def clear():
        reset()
        q.context956=Context()
        q.base956=[]
    def act(h,n):
        mu=before(h,n)
        v=q.context956.read(q.packet,q.track.memory)
        u=np.clip(mu[0].numpy().copy(),-1.,1.)
        q.base956.append(u)
        if not np.any(w) or not np.any(v):return mu
        out=mu.clone()
        out[0]=L.torch.from_numpy(apply(u,v,w))
        return out
    q.location=act
    q.reset_noise=clear
    return q

def tests():
    # Density belongs to the per-episode parameter sample. The action is deterministic.
    x=np.linspace(-.8,.9,DIM)
    def logp(m):
        return -.5*((x-m)/SIGMA)@((x-m)/SIGMA)-DIM*math.log(SIGMA*math.sqrt(2*math.pi))
    diff=np.array([(logp(1.e-6*e)-logp(-1.e-6*e))/2.e-6 for e in np.eye(DIM)])
    err=float(np.max(abs(diff-x/SIGMA**2)))
    assert err<1.e-7
    v=np.array([.2,.4,.3,.1,-.2,.4,-.3,.1])
    jac=np.array([(apply(np.zeros(2),v,.001*e)-apply(np.zeros(2),v,-.001*e))/.002 for e in np.eye(DIM)])
    assert np.linalg.matrix_rank(jac)==2 and np.max(abs(jac.sum(0)-[1.35,0.]))<1.e-5
    mem=parent.tr.Memory()
    obs=np.ones(120);obs[51:53]=0.
    h=Context()
    for k in range(9):
        mem.k=k
        mem.associate(k,[(np.array([.15,-1.6+.04*k]),.23)] if k<5 else [],[],np.zeros(2))
        feat=h.read(obs,mem)
    assert feat[3]>0 and not feat[2] and not np.any(h.history[0])
    assert not Context().history
    return dict(density_fd_error=err,action_rank=2,unpaired_memory=True,prior=parent.synthetic())
