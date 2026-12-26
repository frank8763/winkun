"""Real-valued polynomial interpolation and CUDA broadcast contact clocks."""
from t1168_io import *
import numpy as np, gzip
from collections import defaultdict
angles=np.linspace(-3*np.pi/4,3*np.pi/4,48,dtype=np.float32).astype(float)
beams=np.stack([np.cos(angles),np.sin(angles)],1)
def observe(sequence):
    front={};rear={}
    for i,p in enumerate(sequence):
        dist=6*p[:48]
        for side in (1,-1):
            ix=np.flatnonzero((dist>0)&(dist<1.5)&(side*angles>0))
            if len(ix)<2:continue
            a,b=beams[ix[[0,-1]]]*dist[ix[[0,-1]],None]
            delta=b-a;length=np.linalg.norm(delta)
            if not 1.e-6<length<=.44001:continue
            n=np.array([-delta[1],delta[0]])/length
            mid=(a+b)/2
            point=mid+np.sign(mid@n)*np.sqrt(max(.22**2-length**2/4,0.))*n+[.48,0.]
            track=rear if point[0]<.15 else front
            if i in track:return []
            track[i]=point-p[51:53]*10
    return solve(front,rear,sequence[5,51:53]*10)

def solve(f,r,g):
    valid=sorted(set(f).intersection(r))
    if len(f)<3 or len(valid)<2 or 5 not in f:return []
    keys=sorted(f)
    ids=[keys[0],keys[(len(keys)-1)//2],5]
    t0=(np.array(ids)-5)*.2
    c,b,_=np.linalg.solve(np.vander(t0,3),np.array([f[k]@f[k] for k in ids]))
    norm=np.linalg.norm(f[5])
    if norm==0:return []
    e=f[5]/norm;projection=b/(2*norm);l=c-projection**2
    if l<=0:return []
    cross=np.array([-e[1],e[0]])
    choices=projection*e+np.array([[-1.],[1.]])*np.sqrt(l)*cross
    v=choices[np.argmin(choices[:,1]*(f[5][1]+g[1]))]
    y=[]
    for i in (valid[0],valid[-1]):
        u=f[5]+(.2*(i-5))*v
        phi=np.arctan2(u[1],u[0])-np.arctan2(f[i][1],f[i][0])
        a,b=np.cos(phi),np.sin(phi)
        y.append(np.array([[a,-b],[b,a]])@r[i])
    rv=(y[1]-y[0])/(.2*(valid[-1]-valid[0]))
    return [np.r_[f[5]+g,v].tolist(),np.r_[g+y[0]+.2*(5-valid[0])*rv,rv].tolist()]

def load_pose(p):
    with gzip.open(p,'rt') as fp:
        data=np.array([json.loads(b)['qpos'][:7] for j,b in enumerate(fp,1) if j>=600])
    w,x,y,z=data[:-1,3:7].T
    angle=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    c,s=np.cos(angle[0]),np.sin(angle[0]); rot=np.array([[c,-s],[s,c]])
    return np.c_[(data[:-1,:2]-data[0,:2])@rot,angle-angle[0]],data[0,:2],rot

def fixtures():
    for side in [1,-1]:
        f={};r={};g=np.array([1.7,.04*side])
        for i in range(6):
            t=.2*(i-5);a=.004*t*side
            mat=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
            shifted=np.array([.01*t,.002*t*t])
            f[i]=mat@([.5,side*(.81-.22*t)]-shifted)-mat@(g-shifted)
            r[i]=mat@([-.22,-side*(.675-.25*t)]-shifted)-mat@(g-shifted)
        v=solve(f,r,g)
        assert np.max(np.abs(np.array(v[1])-[-.22,-.675*side,0.,.25*side]))<1e-10
        assert solve({},r,g)==solve(f,{3:r[3]},g)==[]
    for k in [300,299]:
        d=np.zeros((300,2)); d[:,0]=.2;d[:,1]=.525+.0005*(k-np.arange(1,301)-.5)-.305-.22
        assert summarize(d)[2:]==['rear',k]
    assert summarize(np.array([[0.,1.]]))[2:]==['front',1]

def summarize(d):
    hits=np.where((d<=0).any(0),np.argmax(d<=0,axis=0)+1,0)
    q=np.where(hits==0,301,hits)
    return [hits.tolist(),d.min(0).tolist(),['front','rear'][int(q.argmin())] if min(q)<=300 else 'none',
            int(min(q)) if min(q)<=300 else 0]

def distances(keys,pars,poses):
    import torch as t
    def device(x):return t.as_tensor(x,dtype=t.float64,device='cuda')
    rows={}
    for i in range(0,len(keys),128):
        health()
        group=keys[i:i+128]
        lens=[len(poses[n]) for n in group]
        m=device(np.array([pars[k] for k in group]))
        idx=t.repeat_interleave(t.arange(len(group),device='cuda'),t.tensor(lens,device='cuda'))
        times=device(np.concatenate([np.arange(1,j+1) for j in lens]))[:,None,None]*.002
        pose=device(np.vstack([poses[n] for n in group]))
        v=m[idx,:,:2]+times*m[idx,:,2:]-pose[:,None,:2]
        c=pose[:,2,None].cos();s=pose[:,2,None].sin()
        x=(c*v[:,:,0]+s*v[:,:,1]).abs()
        y=(c*v[:,:,1]-s*v[:,:,0]).abs()
        def rect(a,b):return t.hypot(a.clamp_min(0),b.clamp_min(0))
        d=t.minimum(rect(x-.43,y-.27),rect((x-.3).abs()-.12,y-.305))-.22
        assert t.isfinite(d).all()
        rows.update(zip(group,np.split(d.cpu().numpy(),np.cumsum(lens)[:-1]),strict=True))
    return rows

def run():
    out=start('MAIN'); fixtures()
    files={p.parent.name:p for p in (C/'physical').glob('slot*/T1097*-B*/ticks.jsonl.gz')}
    names=sorted(files)
    bank={};sources={};motion={};inputs={};v0=defaultdict(list)
    for i,n in enumerate(names):
        if i%24==0:health()
        with (files[n].parent/'decisions.jsonl').open() as fp:
            fp.readline()
            h=np.array([json.loads(fp.readline())['frame']['packet'] for _ in range(6)])
        assert h.shape==(6,120)
        inputs[n]=tuple(h[-1,117:119])
        motion[n]=observe(h)
        if n.split('-')[2]=='V0':
            bank[n]=load_pose(files[n])
            assert len(bank[n][0])==300
            v0[n.split('-B')[1]].append(n)
    assert len(names)==572 and len(bank)==352
    for n in names:
        src,=[k for k in v0[n.split('-B')[1]] if k.split('-')[1]!=n.split('-')[1]]
        assert inputs[src]==inputs[n]
        sources[n]=src
    valid=[n for n in names if motion[n]]
    d=distances(valid,motion,{n:bank[sources[n]][0] for n in valid})
    pred={n:[sources[n],motion[n],summarize(d[n]) if n in d else []] for n in names}
    path=out/'CUDA_FORECAST.json'
    ctl.put(path,pred);seal=sha(path)
    cards=load(C/'REGISTRATION.json')['cards']
    labels=load(R/'t1168_real_support/TRAIN.json')['findings']['rows']
    actual={};pose={}
    for i,n in enumerate(names):
        if i%24==0:health()
        if n not in bank:bank[n]=load_pose(files[n])
        pose[n],xy,rot=bank[n]
        c=cards[n.rsplit('-B',1)[0]]
        assert c['split']=='TRAIN'
        v=np.array(c['velocity'][:2])
        p=np.array(c['origin'][:2])+v*1.2
        actual[n]=np.column_stack(((p-xy)@rot,v@rot))
    y=distances(valid,motion,pose)
    z=distances(names,actual,pose)
    events={};total=0
    for n in names:
        count=len(pose[n]);total+=count+600
        a=labels[n+':6']
        assert count==a[2] and count>=2
        if n in y:
            m=np.array(motion[n])-actual[n]
            err=np.linalg.norm(m[:,:2]+count*.002*m[:,2:],axis=1).tolist()
            tail=[d[n][count-2:count].tolist(),y[n][-2:].tolist(),z[n][-2:].tolist()]
            res=[summarize(y[n]),summarize(z[n]),err,tail]
        else:res=[[],summarize(z[n]),[],[[],[],z[n][-2:].tolist()]]
        events[n]=[count,a[3],*res]
    assert total==482808 and sha(path)==seal
    finish(out,'MAIN','CUDA_GOAL_INVARIANT',forecast=seal,device_name=__import__('torch').cuda.get_device_name(),
        findings=dict(pred=pred,events=events,steps=total,fixtures=4))
if __name__=='__main__':run()
