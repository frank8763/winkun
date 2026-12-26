"""Offline admission for paired transverse crossings. No action selection."""
import math
from copy import deepcopy
import numpy as np


def pair_ok(slow, fast):
    if not slow or not fast or slow.get('speed')!=0 or fast.get('speed')!=1:
        return False
    a,b=deepcopy(slow),deepcopy(fast)
    try:
        va,vb=a['velocity'][1],b['velocity'][1]
        if va[0]!=0 or vb[0]!=0 or va[1]*vb[1]<=0 or not abs(va[1])<abs(vb[1]):
            return False
        b['speed']=0
        vb[1]=va[1]
        return a==b
    except (IndexError,KeyError,TypeError):
        return False


def schedule(c):
    """Return planned times, not observed collision times. Zero-yaw contract only."""
    x,y,yaw=c['pose']
    p=np.asarray(c['origin'][:2],dtype=float)-[x,y]
    v=np.asarray(c['velocity'][:2],dtype=float)
    if yaw!=0 or p.shape!=(2,2) or v.shape!=(2,2) or not np.isfinite([p,v]).all():
        raise ValueError('unsupported pose or non-finite data')
    a,b=p[:,1]
    u,w=v[:,1]
    if np.any(v[:,0]!=0) or a*b>=0 or a*u>=0 or b*w>=0:
        raise ValueError('requires opposed transverse crossings')
    times=[float((b-a)/(u-w)),float(-a/u),float(-b/w)]
    return dict(roles=bool(p[0,0]>0>p[1,0]),times=times,
                window=all(1.0<=t<=c['limit']/500-.6 for t in times),
                meeting_step=int(math.floor(times[0]*500+.5)))


def reset_check(world, card, qpos):
    """One zero-time evaluation, including wheels, all five cylinders and all contact parts."""
    from t947_range import measure
    if card['pose'][2]!=0 or list(qpos[:2])!=card['pose'][:2] or list(qpos[3:7])!=[1,0,0,0]:
        raise ValueError('reset pose mismatch')
    world.reset(card)
    world.at(card,qpos,0)
    m,d=world.model,world.data
    hits=world.contacts()
    assert len(world.parts)==26 and len(world.persons)==5 and d.time==0
    box=m.geom('chassis_collision').id
    entries=[]
    for j in world.persons:
        vals={i:float(measure(world.mj,m,d,i,j,hits,True)['gap'])*1000 for i in world.parts}
        if not all(map(math.isfinite,vals.values())):
            raise ValueError('non-finite clearance')
        closest=min(vals,key=vals.get)
        touching=sorted(i for i in world.parts if (i,j) in hits)
        entries.append(dict(min_mm=vals[closest],part=int(closest),box_mm=vals[box],
                            contacts=list(map(int,touching)),passed=not touching and vals[closest]>=50))
    return dict(parts=26,pairs=130,obstacles=entries,clear=all(v['passed'] for v in entries))


def admit_pair(slow,fast,static):
    if not pair_ok(slow,fast):
        return False
    try:
        ss=[schedule(z) for z in (slow,fast)]
        return bool(static['clear'] and all(z['roles'] and z['window'] for z in ss))
    except (ValueError,KeyError,TypeError,IndexError):
        return False


def negative_tests(slow,fast,static):
    a,b=deepcopy(slow),deepcopy(fast)
    assert admit_pair(a,b,static)
    tests={'missing':not admit_pair(a,None,static),'swapped_labels':not admit_pair(b,a,static)}
    b['velocity'][0][1]+=.01
    tests['other_speed']=not admit_pair(a,b,static)
    b=deepcopy(fast)
    b['velocity'][1][0]=.01
    tests['longitudinal']=not admit_pair(a,b,static)
    b=deepcopy(fast)
    a['limit']=b['limit']=math.ceil(500*max(schedule(a)['times']+schedule(b)['times']))+1
    tests['no_tail']=not admit_pair(a,b,static)
    a,b=deepcopy(slow),deepcopy(fast)
    for card in [a,b]:
        card['origin'][0][0],card['origin'][1][0]=card['origin'][1][0],card['origin'][0][0]
    tests['roles']=not admit_pair(a,b,static)
    assert all(tests.values())
    return tests


def forward_coordinates(c,q,k):
    w,i,j,h=q[3:7]
    ex=np.array([1-2*(j*j+h*h),2*(i*j+w*h)])
    return ((np.asarray(c['origin'][:2])+k*.002*np.asarray(c['velocity'][:2])-q[:2])@ex).tolist()


def events(c,rows,meet):
    end=len(rows)
    gaps=np.asarray([z['gap'] for z in rows])*1000
    assert gaps.shape==(end,2) and np.isfinite(gaps).all()
    first=[]
    for col in gaps.T:
        ids=np.flatnonzero(col<50)
        first.append(1+int(ids[0]) if ids.size else None)
    last=rows[-1]
    who={():None,('real_circle_obs_0',):0,('real_circle_obs_1',):1}[tuple(last['contact'])]
    assert (who is None and last['status']=='timeout' and end==c['limit']) or (who is not None and last['status']=='collision')
    hit=forward_coordinates(c,rows[-2]['qpos'],end)[who] if who is not None else None
    rel=forward_coordinates(c,rows[meet-1]['qpos'],meet) if end>=meet else None
    return dict(steps=end,hit=who,hit_x=hit,align_x=rel,aligned=end>=meet,
                observed_to_tail=end>=meet+300,first=first,mins=gaps.min(0).tolist(),
                full50=who is None and not any(first),meeting_step=meet)
