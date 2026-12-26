"""T985 training-only paired forks, lossless storage and support accounting."""
from pathlib import Path
from contextlib import contextmanager
from tempfile import TemporaryDirectory
import math, hashlib, zlib, io
import numpy as np
from t980_effect import STATE, SCALE, counts, slots, digest
import t985_independent as check
from t952_trial import fixed,base,read,guard
OUT=fixed.RUNS/'t985_visibility'
N=96
BINS={};LOC={}
BINS['center'],LOC['center']=slots(N)
STREAMS={'physics.f64':136,'geometry.npy':240}

def encode(buf,width):
    offset=len(buf)%width
    assert offset in (0,128)
    trans=np.frombuffer(buf,'u1',offset=offset).reshape(-1,width).T.tobytes()
    return bytes([offset])+buf[:offset]+zlib.compress(trans,2)

def decode(buf,width):
    offset=buf[0]
    return buf[1:offset+1]+np.frombuffer(zlib.decompress(buf[1+offset:]),'u1').reshape(width,-1).T.tobytes()

def store(ep,row):
    # Convert only our own freshly generated scratch streams to canonical lossless form.
    assert ep.is_relative_to(OUT) and not (ep/'DONE.json').exists()
    packed={}
    for name,width in STREAMS.items():
        path=ep/name
        buf=path.read_bytes()
        assert hashlib.sha256(buf).hexdigest()==row['hashes'][name]
        target=ep/(name+'.z')
        with target.open('xb') as f:f.write(encode(buf,width))
        assert decode(target.read_bytes(),width)==buf
        packed[target.name]=fixed.sha(target)
        path.unlink()
    return packed

def raw(ep,name,row):
    f=ep/(name+'.z')
    assert fixed.sha(f)==row['packed'][f.name]
    buf=decode(f.read_bytes(),STREAMS[name])
    assert hashlib.sha256(buf).hexdigest()==row['hashes'][name]
    return buf

def load(ep):
    row=read(ep/'DONE.json')
    assert fixed.sha(ep/'trace.npz')==row['hashes']['trace.npz']
    with np.load(ep/'trace.npz',allow_pickle=False) as tr:z=dict(tr)
    a=np.frombuffer(raw(ep,'physics.f64',row),'<f8').reshape(-1,17)
    g=np.load(io.BytesIO(raw(ep,'geometry.npy',row)),allow_pickle=False)
    assert len(g)==len(a)+1==row['steps']+1
    return z,a,g

@contextmanager
def view(work,ep,row):
    with TemporaryDirectory(dir=work) as scratch:
        target=Path(scratch)/ep.relative_to(OUT)
        target.mkdir(parents=True)
        for key in (*row['hashes'],'DONE.json'):
            buf=raw(ep,key,row) if key in STREAMS else (ep/key).read_bytes()
            (target/key).write_bytes(buf)
        yield Path(scratch),target

def loc(role,j):
    s,i=LOC[role][j]
    return OUT/role/f'slot{s}'/str(i)

def late(z,a,g,c):
    hits=(z['ids']==1).any(1)
    for k in range(6,len(hits)):
        if hits[k] or not hits[k-1] or hits[:k].sum()<2:continue
        x,y,yaw=z['poses'][k]
        dx,dy=a[100*k-1,9:11]-[x+.48*math.cos(yaw),y+.48*math.sin(yaw)]
        angle=abs(math.remainder(math.atan2(dy,dx)-yaw,2*math.pi))
        radius=math.asin(min(1.,c['radii'][1]/math.hypot(dx,dy)))
        if angle-radius>3*math.pi/4+1e-6:return k
    return None

def centers():
    return [(f'L{i:02d}','center',dict(sha=STATE,seed=None,fork=None)) for i in range(N)]

def schedule(d,cold=False):
    forks={};items=[]
    for i,(key,_,_) in enumerate(centers()):
        guard()
        z,a,g=load(loc('center',i))
        k=(check.late if cold else late)(z,a,g,d['cards'][key])
        if k is not None:
            assert k>5 and k<len(z['actions'])
            for bound in (k,k+1):
                sub={n:z[n][:bound] for n in ('ids','poses')}
                assert (check.late if not cold else late)(sub,a[:100*(bound-1)],g[:100*(bound-1)+1],d['cards'][key])==(k if bound>k else None)
        forks[key]=dict(early=5 if len(z['actions'])>5 else None,late=k)
        for time,t in forks[key].items():
            if t is None:continue
            for j in range(2):
                items.append([key,time+'_'+'ab'[j],dict(seed=985000+i*2+j,sha=STATE,fork=t)])
    assert 16<=len(items)<=384
    bins,_=slots(len(items))
    return dict(forks=forks,items=items,bins=bins,center_sha=fixed.sha(OUT/'center/RESULT.json'))

def configure(q):
    BINS['measure']=q['bins']
    LOC['measure']={j:(s,i) for s,b in enumerate(q['bins']) for i,j in enumerate(b)}
    assert sorted(LOC['measure'])==list(range(len(q['items'])))

def perturb(cfg):
    eps=np.zeros((84,2))
    if cfg['seed'] is not None:eps[cfg['fork']]=np.random.default_rng(cfg['seed']).normal(size=2)*SCALE
    return eps

def prefix(z,a,g,mu,j):
    return digest(z['initial'],z['goal'],z['states'][:j+1],z['ids'][:j+1],z['poses'][:j+1],
                  z['actions'][:j],mu[:j+1],a[:100*j],g[:100*j+1])

def row(key,arm,cfg,r,mu,latent,z,a,g,gap,contact,cold,q,source):
    j=cfg['fork'];i=int(key[1:]);goal=r['outcome']=='arrival'
    out=dict(key=key,arm=arm,goal=goal,clear=bool(goal and min(gap)>=.05),outcome=r['outcome'],
        gap=gap,steps=len(a),decisions=len(mu),contact=contact,stopped=r['stopped_hit'],source=base.pin(source))
    if j is None:
        assert arm=='center' and np.array_equal(latent,mu)
        return dict(**out,prefix={name:prefix(z,a,g,mu,k) for name,k in q['forks'][key].items() if k is not None})
    assert j<len(mu) and q['forks'][key][arm.split('_')[0]]==j
    seed=985000+2*i+int(arm.endswith('b'))
    assert seed==cfg['seed']
    rng=np.random.default_rng(seed)
    expect=mu.copy();expect[j]+=[rng.standard_normal()*x for x in SCALE]
    assert np.array_equal(expect,latent)
    b=j*100
    if cold:
        v=min(float(min(g[b:,col])) for col in (20,21,22))
        before=min(float(min(g[:b+1,col])) for col in (20,21,22))
    else:v=float(g[b:,20:23].min());before=float(g[:b+1,20:23].min())
    future=0. if contact is not None else v
    return dict(**out,k=j,seed=seed,mu=mu[j].tolist(),action=z['actions'][j].tolist(),
        prefix=prefix(z,a,g,mu,j),prefix_min=before,future_min=future,cost=min(1.,max(0.,1.-future/.10)))

def summary(rows):
    result={}
    for when in ('early','late'):
        result[when]={}
        for side in ('front','rear','all'):
            roots=[r for r in rows if side=='all' or r['side']==side]
            a=[(r['center'],r[when]) for r in roots if r[when] is not None]
            val=[p for _,p in a if p['prefix_min']>=.05]
            safe=sum(r['center'] for r in roots)
            result[when][side]=dict(roots=len(roots),observed=len(a),valid=len(val),prior_breach=len(a)-len(val),
                active=sum(abs(p['cost'][0]-p['cost'][1])>=.01 for p in val),
                rescue=sum(not base_ok and any(p['clear']) for base_ok,p in a),
                harm=sum(base_ok and not all(p['clear']) for base_ok,p in a),
                switches=sum(p['clear'][0]!=p['clear'][1] for _,p in a),unsafe_center=len(roots)-safe,safe_center=safe)
    r=result['late']['rear']
    result['passed']=all(r[k]>=v for k,v in zip(('valid','active','rescue'),(12,8,2)))
    return result

def analyze(rows,q,cold):
    table=[];offset=N
    for i,(key,_,_) in enumerate(centers()):
        center=rows[i]
        assert key==center['key'] and center['arm']=='center'
        r=dict(key=key,side='front' if i%4<2 else 'rear',center=center['clear'])
        for time,j in q['forks'][key].items():
            if j is None:
                r[time]=None
                continue
            a,b=rows[offset:offset+2];offset+=2
            assert a['key']==b['key']==key and (a['arm'],b['arm'])==(time+'_a',time+'_b')
            assert a['prefix']==b['prefix']==center['prefix'][time]
            assert a['prefix_min']==b['prefix_min'] and a['mu']==b['mu'] and a['action']!=b['action']
            r[time]=dict(k=j,prefix_min=a['prefix_min'],cost=[a['cost'],b['cost']],clear=[a['clear'],b['clear']],first=offset-2)
        table.append(r)
    assert offset==len(rows)
    info=(check.independent if cold else summary)(table)
    tot=counts(rows)
    info['eligible']=info['passed'] and tot['boundary']==0 and info['early']['all']['observed']==N
    return dict(support=info,table=table,totals=tot,
        by_arm={k:counts([r for r in rows if r['arm'].startswith(k)]) for k in ('center','early','late')})

def synthetic():
    assert check.synthetic()
    for width,offset in [(136,0),(240,128)]:
        b=np.random.default_rng(985).bytes(30*width+offset)
        assert decode(encode(b,width),width)==b
    z=dict(ids=np.full((8,48),-1),poses=np.zeros((8,3)))
    z['ids'][[0,5],0]=1;a=np.zeros((700,17));g=np.zeros((701,30))
    a[599,9]=-.5
    c={'radii':[.20,.23,.24]}
    assert late(z,a,g,c)==check.late(z,a,g,c)==6
    return True
