"""Offline scan alignment and sparse-arc diagnostic. Never passed to the actor."""
import io, math, os
import numpy as np
import t990_confirm as stream
from t1003_readback import plan, read, fixed, s, OUT as RAW, AUTH as SOURCE

ANGLE=np.linspace(-.75*np.pi,.75*np.pi,48,dtype='f4').astype(float)
EPS=1e-12


def load(row,cold):
    root=fixed.ROOT/row['source']
    assert root.resolve().is_relative_to(RAW)
    if not cold:return plan.load(root)
    done=read(root/'DONE.json')
    with np.load(root/'trace.npz',allow_pickle=False) as archive:
        z=dict(archive)
    assert stream._sha(root/'trace.npz')==done['hashes']['trace.npz']
    b=np.frombuffer(stream._unpack(root,done,'physics.f64',136),'<f8').reshape(-1,17)
    g=np.load(io.BytesIO(stream._unpack(root,done,'geometry.npy',240)),allow_pickle=False)
    assert len(b)==len(g)-1==row['steps']==done['steps']
    assert np.array_equal(g[1:,:2],b[:,:2]) and np.array_equal(b[-1,3:7],z['flags'])
    assert done['outcome']==row['outcome'] and done['key']==row['key']
    return z,b,g


def outside(xy,pose,radius,cold):
    x,y,h=map(float,pose)
    a,b=xy[0]-x,xy[1]-y
    if cold:
        u=a*math.cos(h)+b*math.sin(h)-.48
        v=b*math.cos(h)-a*math.sin(h)
        edge=math.radians(135)+1e-6
        return bool(-u*math.sin(edge)-abs(v*math.cos(edge))>radius)
    dx,dy=a-.48*math.cos(h),b-.48*math.sin(h)
    angle=abs(math.remainder(math.atan2(dy,dx)-h,2*math.pi))
    return bool(angle-math.asin(min(1.,radius/math.hypot(dx,dy)))>.75*math.pi+1e-6)


def echo(z,b,c,j,k,cold):
    pose=z['poses'][k]
    xy=c['org'][j] if not k else b[100*k-1,7+2*j:9+2*j]
    if k: assert np.array_equal(b[100*k-1,:3],pose)
    r=c['radii'][j]
    blind=outside(xy,pose,r,cold)
    hit=np.flatnonzero(z['ids'][k]==j)
    assert not (blind and len(hit))
    x,y,h=pose
    for a in hit:
        d=6.*float(z['states'][k,a])
        px=x+.48*math.cos(h)+d*math.cos(h+ANGLE[a])
        py=y+.48*math.sin(h)+d*math.sin(h+ANGLE[a])
        assert abs(math.hypot(px-xy[0],py-xy[1])-r)<5.e-6
    return dict(n=len(hit),outside=blind,k=k)


def clusters(x,j,cold):
    # Convert to a frame centered on the initial vehicle, with initial forward = +x.
    seq=[]
    for v in x:
        if cold:
            a=complex(x[0,50],x[0,49])/complex(v[50],v[49])
            a/=abs(a)
            group=[]
            for k,d in enumerate(v[:48]*6.):
                if d>=2.:continue
                if not group or group[-1][-1]!=k-1 or abs(d-6*v[k-1])>.38:group.append([])
                group[-1].append(k)
            parts=[]
            for ids in group:
                pts=[]
                for k in ids:
                    ray=complex(math.cos(ANGLE[k]),math.sin(ANGLE[k]))
                    p=(.48+6*v[k]*ray-10*complex(*v[51:53]))*a+10*complex(*x[0,51:53])
                    pts.append((p.real,p.imag))
                parts.append(np.array(pts))
        else:
            h=math.atan2(x[0,49],x[0,50])-math.atan2(v[49],v[50])
            rot=np.array([[math.cos(h),math.sin(h)],[-math.sin(h),math.cos(h)]])
            rng=v[:48]*6.
            ix=np.flatnonzero(rng<2.)
            group=np.split(ix,1+np.flatnonzero((np.diff(ix)>1)|(abs(np.diff(rng[ix]))>.38)))
            q=rng[:,None]*np.c_[np.cos(ANGLE),np.sin(ANGLE)]
            pts=(q+[.48,0]-10*v[51:53])@rot+10*x[0,51:53]
            parts=[pts[idx] for idx in group if len(idx)]
        parts=[a for a in parts if (np.mean(a[:,0])>0)==(j==0)]
        seq.append(min(parts,key=lambda arr:math.hypot(*arr.mean(0))) if parts else np.empty((0,2)))
    return seq


def geo(x,j,cold):
    # No ID, true pose, true velocity or true radius in this check.
    parts=clusters(x,j,cold)
    a=max(parts,key=len)
    if len(a)<3 or min(len(parts[i]) for i in (3,5))<2:return None
    mid=a.mean(0)
    aa=a-mid
    if cold:
        # Solve for the constant term as well; separate QR-based inverse.
        design=np.column_stack([2*aa,np.ones(len(a))])
        q,r=np.linalg.qr(design)
        if abs(np.diag(r)).min()<1e-10:return None
        cx=mid[0]+np.linalg.solve(r,q.T@np.sum(aa**2,axis=1))[0]
    else:
        rr=(aa**2).sum(1)
        center,_,rank,_=np.linalg.lstsq(2*aa,rr-rr.mean(),rcond=1e-10)
        if rank<2:return None
        cx=mid[0]+center[0]
    def y(p):
        u,v=p.T
        if np.ptp(v)<1e-8:return None
        if cold:
            vv=v-np.mean(v)
            return np.linalg.lstsq(np.c_[2*vv,np.ones(len(vv))],(u-cx)**2+v**2,rcond=None)[0][0]
        sq=(u-cx)**2+v**2
        return ((sq-sq.mean())@(v-v.mean()))/(2*np.sum((v-v.mean())**2))
    early,now=y(parts[3]),y(parts[5])
    if early is None or now is None or now*(now-early)>=0 or abs(now-early)<1e-8:return None
    return float(1.+.4*now/(early-now))


def sample(i,rows,card,cold):
    center=rows[i]
    z,b,g=load(center,cold)
    key=f'L{i:02d}'
    assert center['key']==key and center['arm']=='center' and card['family']==i//4
    x=z['states'][:6].astype(float)
    ids=z['ids'][:6].astype(int)
    people=[]
    for j in (0,1):
        crossing=card['crossings'][j]
        if cold:
            path=card['paths'][j]
            crossing=.5+(card['pose'][1]-card['org'][j][1]-.5*path[0][2])/path[1][2]
            assert abs(crossing-card['crossings'][j])<1e-11
        if cold:
            n=500+int(g[500:,20+j].tolist().index(min(g[500:,20+j])))
        else:n=500+int(g[500:,20+j].argmin())
        k=min(n//100,len(z['ids'])-1)
        near=echo(z,b,card,j,k,cold)
        near.update(t=n*.002,gap=float(g[n,20+j]))
        people.append(dict(crossing=crossing,geometry=geo(x,j,cold),near=near,
                      prefix=[echo(z,b,card,j,m,cold) for m in range(6)]))
    cost=[];actions=[];limiter=[];times=[];front_rear_gaps=[]
    for v,arm in enumerate(('drive_a','drive_b')):
        row=rows[192+2*i+v]
        assert row['key']==key and row['arm']==arm and row['k']==5
        q,a,d=load(row,cold)
        assert np.array_equal(q['states'][:6],x) and np.array_equal(q['ids'][:6],ids)
        assert np.array_equal(g[:501],d[:501]) and np.array_equal(q['actions'][5],row['action'])
        gap=d[500:,20:23]
        if cold:
            distances=[float(min(col)) for col in gap.T]
            limit=distances.index(min(distances))
            moment=int(np.flatnonzero(gap[:,limit]==distances[limit])[0])
        else:
            distances=gap.min(0).tolist()
            limit=int(np.argmin(distances))
            moment=int(np.argmin(gap[:,limit]))
        if a[-1,3]:
            limit=row['contact'];moment=len(gap)-1
        c=max(0.,min(1.,1.-(0. if a[-1,3] else min(distances))/.1))
        assert c==row['cost'] and row['prefix_min']==float(g[:501,20:23].min())
        actions.append(row['action']);cost.append(c);limiter.append(limit)
        times.append((moment+500)*.002);front_rear_gaps.append(distances[:2])
    return dict(key=key,x=x.tolist(),ids=ids.tolist(),people=people,actions=actions,
                cost=cost,limiter=limiter,limit_times=times,gaps=front_rear_gaps,
                prefix=float(g[:501,20:23].min()))


def work(path,spec,role,slot):
    cold=role=='cold'
    assert role in ('raw','cold')
    s.guard()
    assert os.sched_getaffinity(0)=={s.workers.CPUS[slot]}
    cards=read(SOURCE)['cards'];data=read(RAW/'score/RESULT.json')['rows']
    out=[]
    for i in range(slot,192,16):
        s.guard()
        out.append(sample(i,data,cards[f'L{i:02d}'],cold))
    return dict(rows=out,cpu=int(open('/proc/self/stat').read().rsplit(')',1)[1].split()[36]),
                episodes=3*len(out))
