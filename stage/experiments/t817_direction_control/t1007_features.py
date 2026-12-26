"""Six observed frames only. Extractors receive neither IDs, labels nor layout keys."""
import io,math,os
import numpy as np
from t1005_beams import clusters
from t1006_readback import R,read,s,plan,fixed
from t1006_pending import OUT as RAW
from t990_confirm import _sha,_unpack

SETS=(R/'t997_rate',R/'t1001_timing_rep',R/'t1003_risk_readout',RAW)
DIMS=21
N=192


def arc(x,j,cold):
    seq=clusters(x,j,cold)
    pts=max(seq,key=len)
    if len(pts)<3 or any(len(seq[k])<2 for k in (3,5)):return None
    if cold:
        # Geometric relation x²+y² = 2cx*x + 2cy*y + r²-cx²-cy².
        mat=np.c_[2*pts,np.ones(len(pts))]
        q,r=np.linalg.qr(mat)
        if np.min(abs(r.diagonal()))<1e-10:return None
        cx,cy,c0=np.linalg.solve(r,q.T@np.sum(pts**2,1))
        rad=math.sqrt(max(0.,c0+cx**2+cy**2))
    else:
        mid=pts.mean(0);u=pts-mid
        sq=(u**2).sum(1)
        offset,_,rank,_=np.linalg.lstsq(2*u,sq-sq.mean(),rcond=1e-10)
        if rank!=2:return None
        cx,cy=mid+offset
        rad=np.sqrt(np.mean(((u-offset)**2).sum(1)))
    ys=[]
    for k in (3,5):
        a,b=seq[k].T
        if np.ptp(b)<1e-8:return None
        f=(a-cx)**2+b*b
        if cold:
            y=np.linalg.lstsq(np.c_[2*b,np.ones(len(b))],f,rcond=None)[0][0]
        else:
            u=b-b.mean()
            y=((f-f.mean())@u)/(2*(u@u))
        ys.append(y)
    before,now=ys
    if now*(now-before)>=0 or abs(now-before)<1e-8:return None
    speed=abs(now-before)/.4
    return [float(v) for v in (cx,rad,abs(now),speed,abs(now)/speed)],(1 if cy>=0 else -1)


def observation(x,commands,cold):
    assert x.shape==(6,120) and commands.shape==(2,2)
    target=[arc(x,j,cold) for j in (0,1)]
    if None in target:return None
    mirror=target[0][1]
    goal=x[0,51:53]*10
    v=x[-1]
    if cold:
        z=complex(x[0,50],x[0,49])/complex(v[50],v[49])
        z=z/abs(z)
        yaw=math.atan2(z.imag,z.real)
        delta=complex(*goal)-10*complex(*v[51:53])*z
        u,w=delta.real,delta.imag
    else:
        yaw=math.remainder(math.atan2(x[0,49],x[0,50])-math.atan2(v[49],v[50]),2*math.pi)
        cs,sn=math.cos(yaw),math.sin(yaw)
        u,w=goal-10*v[51:53]@np.array([[cs,sn],[-sn,cs]])
    assert commands[0,0]<commands[1,0] and commands[0,1]==commands[1,1]
    vec=target[0][0]+target[1][0]+[goal[0],mirror*goal[1],u,mirror*w,mirror*yaw,
            v[53],v[54]*mirror,v[55]*2*mirror,*commands[:,0],commands[0,1]*mirror]
    assert len(vec)==DIMS and np.isfinite(vec).all()
    return list(map(float,vec))


def episode(folder,row,cold):
    root=(fixed.ROOT/row['source']).resolve()
    assert root.is_relative_to(folder)
    if not cold:return plan.load(root)
    d=read(root/'DONE.json')
    assert _sha(root/'trace.npz')==d['hashes']['trace.npz']
    with np.load(root/'trace.npz',allow_pickle=False) as f:z=dict(f)
    b=np.frombuffer(_unpack(root,d,'physics.f64',136),'<f8').reshape(-1,17)
    g=np.load(io.BytesIO(_unpack(root,d,'geometry.npy',240)),allow_pickle=False)
    assert np.array_equal(g[1:,:2],b[:,:2]) and len(b)==row['steps']==d['steps']
    assert np.array_equal(z['flags'],b[-1,3:7])
    return z,b,g


def windows(b,g,cold):
    if len(b)<600:return None
    if cold:
        return [5*math.fsum(math.dist(b[j-1,:2],b[j,:2]) for j in range(k,k+100)) for k in (400,500)]
    return (np.linalg.norm(np.diff(g[400:601,:2],axis=0),axis=1).reshape(2,100).sum(1)/.2).tolist()


def example(folder,rows,i,cold):
    center=rows[i];key=f'L{i:02d}'
    assert center['key']==key and center['arm']=='center'
    z,b,g=episode(folder,center,cold)
    x=z['states'][:6].astype(float)
    seen=z['ids'][:6].astype(int)
    commands=[];gaps=[];safe=[];cost=[]
    speeds=[windows(b,g,cold)];actual=[]
    for m,arm in enumerate(('drive_a','drive_b')):
        row=rows[N+2*i+m]
        assert row['key']==key and row['arm']==arm and row['k']==5
        q,y,d=episode(folder,row,cold)
        assert np.array_equal(x,q['states'][:6]) and np.array_equal(q['ids'][:6],seen)
        assert np.array_equal(b[:500],y[:500]) and np.array_equal(d[:501],g[:501])
        assert np.array_equal(q['actions'][5],row['action']) and row['prefix_min']==g[:501,20:23].min()
        a=d[500:,20:23]
        gap=[float(min(u)) for u in a.T] if cold else np.min(a,0).tolist()
        assert gap[2]>.15
        if y[-1,3]:
            assert row['contact'] in (0,1)
            gap[row['contact']]=0.
        label=float(np.clip(1.-min(gap)/.1,0.,1.))
        ok=bool(y[-1,4] and not y[-1,3] and not y[-1,6] and min(gap)>=.05 and row['prefix_min']>=.05)
        assert label==row['cost'] and ok==row['clear']
        # Report the measured change in speed over the 0.2 s action, not a command proxy.
        speeds.append(windows(y,d,cold))
        commands.append(row['action']);gaps.append(gap[:2]);safe.append(ok);cost.append(label)
        actual.append(q['actions'][5].tolist())
    assert commands==actual
    a=np.array(actual,dtype=float)
    features=observation(x,a,cold)
    if cold:
        scan=[[[1.-float(w) for w in v[:48]]+list(v[48:57])+list(v[117:119]) for v in x]][0]
    else:scan=np.c_[1.-x[:,:48],x[:,48:57],x[:,117:119]].tolist()
    res=dict(index=i,feature=features,key=key,gaps=gaps,cost=cost,safe=safe,
        center=bool(center['clear']),speed_windows=speeds,prefix=float(g[:501,20:23].min()))
    if folder==RAW:res.update(commands=commands,pack=scan,ids=seen.tolist())
    return res


def extract(path,spec,role,slot):
    assert role in ('raw','cold') and os.sched_getaffinity(0)=={s.workers.CPUS[slot]}
    out=[]
    for folder in SETS:
        s.guard()
        rows=read(folder/'score/RESULT.json')['rows']
        assert len(rows)==576
        for i in range(slot,N,16):
            s.guard()
            out.append(dict(dataset=folder.name,**example(folder,rows,i,role=='cold')))
    return dict(rows=out,cpu=int(open('/proc/self/stat').read().rsplit(')',1)[1].split()[36]),
                episodes=3*len(out))
