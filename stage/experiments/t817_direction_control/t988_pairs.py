"""T988 training-only paired forks, lossless storage and support accounting."""
from pathlib import Path
from contextlib import contextmanager
from tempfile import TemporaryDirectory
import math, hashlib, zlib, io
import numpy as np
from t980_effect import STATE, SCALE, counts, slots, digest
import t985_independent as geocheck
import t988_independent as check
from t952_trial import fixed,base,read,guard
OUT=fixed.RUNS/'t988_axes'
N=96
BINS={};LOC={}
AXES=('drive','steer')
def balanced(n):
    bins=[[] for _ in range(16)]
    for i in range(n):
        z,v=divmod(i,16);bins[(v-z)%16].append(i)
    loc={j:(s,k) for s,block in enumerate(bins) for k,j in enumerate(block)}
    assert sorted(loc)==list(range(n))
    return bins,loc
BINS['center'],LOC['center']=balanced(N)
def when(i):return 'early' if i%8<4 else 'late'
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
        assert d['cards'][key]['layout']==('front' if i%4<2 else 'rear')
        when_i=when(i)
        if when_i=='early':
            k=5 if len(z['actions'])>5 else None
        else:
            k=(geocheck.late if cold else late)(z,a,g,d['cards'][key])
            if k is not None:
                assert 5<k<len(z['actions'])
                for n in (k,k+1):
                    sub={name:z[name][:n] for name in ('ids','poses')}
                    assert (late if cold else geocheck.late)(sub,a[:100*(n-1)],g[:100*(n-1)+1],d['cards'][key])==(k if n>k else None)
        forks[key]={axis:k for axis in AXES}
        if k is not None:
            for axis in AXES:
                for sign,suffix in ((-1,'a'),(1,'b')):
                    items.append([key,axis+'_'+suffix,dict(seed=None,axis=axis,sign=sign,sha=STATE,fork=k)])
    assert 16<=len(items)<=384
    bins,_=balanced(len(items))
    return dict(forks=forks,items=items,bins=bins,center_sha=fixed.sha(OUT/'center/RESULT.json'))

def configure(q):
    BINS['measure']=q['bins']
    LOC['measure']={j:(s,i) for s,b in enumerate(q['bins']) for i,j in enumerate(b)}
    assert sorted(LOC['measure'])==list(range(len(q['items'])))

def perturb(cfg):
    eps=np.zeros((84,2))
    if cfg['fork'] is not None:
        k=AXES.index(cfg['axis'])
        eps[cfg['fork'],k]=cfg['sign']*SCALE[k]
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
    axis,suffix=arm.split('_')
    col=0 if axis=='drive' else 1
    sign=-1 if suffix=='a' else 1
    assert axis==cfg['axis'] and cfg['sign']==sign and cfg['seed'] is None
    expect=mu.copy();expect[j,col]+=sign*(.40 if col==0 else .31)
    assert np.array_equal(expect,latent)
    center=np.tanh(mu[j]).astype('f4')
    assert center[1-col]==z['actions'][j,1-col] and (z['actions'][j,col]-center[col])*sign>0
    b=j*100
    if cold:
        v=min(float(min(g[b:,col])) for col in (20,21,22))
        before=min(float(min(g[:b+1,col])) for col in (20,21,22))
    else:v=float(g[b:,20:23].min());before=float(g[:b+1,20:23].min())
    future=0. if contact is not None else v
    return dict(**out,k=j,axis=axis,sign=sign,reference=center.tolist(),mu=mu[j].tolist(),action=z['actions'][j].tolist(),
        prefix=prefix(z,a,g,mu,j),prefix_min=before,future_min=future,cost=min(1.,max(0.,1.-future/.10)))

def summary(table):
    out={}
    names=['all','front','rear','front_early','front_late','rear_early','rear_late']
    effect=np.zeros(N,dtype=int)
    groups={key:[i for i,r in enumerate(table) if key in ('all',r['side'],r['side']+'_'+r['time'])] for key in names}
    for axis in AXES:
        out[axis]={}
        for group,ids in groups.items():
            items=[(table[i]['center'],table[i][axis]) for i in ids if table[i][axis]]
            valid=[p for _,p in items if p['prefix_min']>=.05]
            d=[p['cost'][0]-p['cost'][1] for p in valid]
            safe=sum(table[i]['center'] for i in ids)
            out[axis][group]=dict(roots=len(ids),observed=len(items),valid=len(d),active=sum(abs(z)>=.01 for z in d),
                lower=sum(z>=.01 for z in d),higher=sum(z<=-.01 for z in d),
                rescue=sum(not c and any(p['clear']) for c,p in items),harm=sum(c and not all(p['clear']) for c,p in items),
                switches=sum(sum(p['clear'])==1 for _,p in items),safe_center=safe,unsafe_center=len(ids)-safe,
                saturated_zero=sum(p['cost']==[0.,0.] for _,p in items),saturated_one=sum(p['cost']==[1.,1.] for _,p in items))
    for i,r in enumerate(table):
        p=r['drive']
        if p and p['prefix_min']>=.05:
            d=p['cost'][0]-p['cost'][1]
            effect[i]=int(d>=.01)-int(d<=-.01)
    gen=np.random.default_rng(988)
    draws=[effect[gen.choice(groups[k],(10000,24))].sum(1) for k in names[3:]]
    ci=np.quantile((draws[2]+draws[3]-draws[0]-draws[1])/48,[.025,.975]).tolist()
    drive=out['drive'];f,r=drive['front'],drive['rear']
    diff=(r['lower']-r['higher']+f['higher']-f['lower'])/48
    ok=all([diff>=.25,ci[0]>0,min(f['active'],r['active'])>=12,5*f['higher']>=3*f['active'],5*r['lower']>=3*r['active'],
            min(out[k]['all']['observed'] for k in AXES)>=88,
            all(drive[k]['higher']>drive[k]['lower'] for k in names[3:5]),all(drive[k]['lower']>drive[k]['higher'] for k in names[5:])])
    return dict(arms=out,ci=ci,difference=diff,passed=ok)

def analyze(rows,q,cold):
    table=[];offset=N
    for i,(key,_,_) in enumerate(centers()):
        center=rows[i]
        assert key==center['key'] and center['arm']=='center'
        r=dict(key=key,side='front' if i%4<2 else 'rear',time=when(i),center=center['clear'])
        for col,axis in enumerate(AXES):
            j=q['forks'][key][axis]
            if j is None:
                r[axis]=None
                continue
            a,b=rows[offset:offset+2];offset+=2
            assert a['key']==b['key']==key and (a['arm'],b['arm'])==(axis+'_a',axis+'_b')
            assert a['prefix']==b['prefix']==center['prefix'][axis]
            assert a['prefix_min']==b['prefix_min'] and a['mu']==b['mu'] and a['reference']==b['reference']
            assert a['action'][col]<a['reference'][col]<b['action'][col]
            assert a['action'][1-col]==a['reference'][1-col]==b['action'][1-col]
            r[axis]=dict(k=j,prefix_min=a['prefix_min'],cost=[a['cost'],b['cost']],clear=[a['clear'],b['clear']],first=offset-2)
        table.append(r)
    assert offset==len(rows)
    info=(check.independent if cold else summary)(table)
    tot=counts(rows)
    info['eligible']=info['passed'] and tot['boundary']==0 and all(r['drive'] for r in table if r['time']=='early')
    return dict(support=info,table=table,totals=tot,
        by_arm={k:counts([r for r in rows if r['arm'].startswith(k)]) for k in ('center',*AXES)})

def synthetic():
    assert check.synthetic() and geocheck.synthetic()
    rng=np.random.default_rng(9881);table=[]
    for i in range(96):
        row=dict(key=f'L{i:02d}',time=when(i),side='front' if i%4<2 else 'rear',center=bool(i%2))
        for j,axis in enumerate(AXES):
            for sign in [-1,1]:
                v=perturb(dict(axis=axis,sign=sign,fork=6))
                assert v[6,j]==sign*SCALE[j] and np.count_nonzero(v)==1
            row[axis]=None if i%19==0 else dict(k=5 if when(i)=='early' else 8,prefix_min=.049 if i%23==0 else .12,
                clear=[bool(i%3),bool(i%2)],cost=rng.random(2).tolist() if i%7 else [0.,0.])
        table.append(row)
    assert check.independent(table)==summary(table)
    return True
