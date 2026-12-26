"""J/K: 48 independent mirror pairs, no outcome-conditioned or model-conditioned actions."""
import numpy as np
import t988_pairs as codec
from t988_pairs import balanced,load,loc,store,view,counts,STATE,SCALE,BINS,LOC,configure,prefix
from t952_trial import fixed,base,guard,read
import t990_confirm as check
OUT=codec.OUT=fixed.RUNS/'t1030_mirror'
N=codec.N=96
BINS['center'],LOC['center']=balanced(N)
ALT='379cfb85e47e5ecf3d074302b096f8dee7044bcdefe806f5ebead58791b600e1'
AXES=('drive','steer')
SINGLE=['base','advance','unbraked']
MULTI=['minus','plus']
SPEC=SINGLE+MULTI
def policy(i):return (STATE,ALT)[(i//2)%2]
def centers():return [(f'L{i:02d}','center',dict(seed=None,sha=policy(i),fork=None)) for i in range(N)]
def perturb(cfg):
    eps=np.zeros((84,2))
    if cfg['fork'] is None:return eps
    name=cfg['name'];k=1 if name in ('advance','unbraked') else 4
    assert name in SPEC and cfg['fork']==k
    eps[k:18,0]=.4
    if name!='unbraked':eps[18:30,0]=-.4
    if name in MULTI:eps[4,1]=-.31 if name=='minus' else .31
    return eps
def schedule(d,cold=False):
    items=[];sequence=[]
    for i,(key,_,_) in enumerate(centers()):
        guard();r=read(loc('center',i)/'DONE.json')
        assert r['key']==key and r['steps']>1400
        for name in SPEC:
            (items if name in SINGLE else sequence).append([key,name,dict(seed=None,sha=policy(i),fork=1 if name in ('advance','unbraked') else 4,name=name)])
    return dict(items=items,sequence=sequence,bins=balanced(len(items))[0],seq_bins=balanced(len(sequence))[0],center_sha=fixed.sha(OUT/'center/RESULT.json'))
def configure(q):
    codec.configure(q)
    BINS['sequence'],LOC['sequence']=balanced(len(q['sequence']))
    assert BINS['sequence']==q['seq_bins']
def match_check(q):
    configure(q);rows=[]
    for i in range(N):
        guard();ep=loc('measure',i*3);d=read(ep/'DONE.json')
        for f in ('replay.npz','clone_steps.u8'):assert fixed.sha(ep/f)==d['hashes'][f]
        assert (ep/'clone_steps.u8').read_bytes()==b'1'*8400
        with np.load(ep/'replay.npz',allow_pickle=False) as z:
            series=z['series'];actions=z['actions'];hits=z['events']
        real,b,g=load(ep)
        assert np.array_equal(real['actions'][:14],actions[3])
        err=float(abs(g[1:1401][:,[0,1,7,9,11,12]]-series[3]).max())
        assert err<=1e-9,err
        rows.append(dict(i=i,error=err,hits=hits.tolist()))
    return dict(rows=rows,n=len(rows),clones=N*8400,measure_sha=fixed.sha(OUT/'measure/RESULT.json'))
def row(key,arm,cfg,r,mu,latent,z,a,g,gap,contact,cold,q,source):
    j=cfg['fork'];goal=r['outcome']=='arrival'
    out=dict(key=key,arm=arm,goal=goal,clear=bool(goal and min(gap)>=.05),outcome=r['outcome'],
        gap=gap,steps=len(a),decisions=len(mu),contact=contact,stopped=r['stopped_hit'],source=base.pin(source))
    assert len(mu)>=14 and np.array_equal(mu+perturb(cfg)[:len(mu)],latent)
    assert arm==cfg.get('name','center')
    return dict(**out,k=j,prefix=prefix(z,a,g,mu,1),prefix4=prefix(z,a,g,mu,4),mu=mu[:30].tolist())
def analyze(rows,q,cold):
    assert len(rows)==N*6
    by={a:counts([r for r in rows if r['arm']==a]) for a in ['center']+SPEC}
    assert all(v['n']==N for v in by.values())
    for i,(key,_,_) in enumerate(centers()):
        cur=[rows[i],*rows[N+3*i:N+3*i+3],*rows[4*N+2*i:4*N+2*i+2]]
        assert [r['arm'] for r in cur]==['center']+SPEC and all(r['key']==key and r['prefix']==cur[0]['prefix'] for r in cur)
        assert all(cur[k]['prefix4']==cur[0]['prefix4'] for k in [1,4,5])
    match=read(OUT/'matched/RESULT.json')
    return dict(totals=counts(rows),by_arm=by,support=dict(passed=match['n']==N,paired=N,matched=match['n']))
def synthetic():
    seq=[perturb(dict(fork=1 if k in ('advance','unbraked') else 4,name=k)) for k in SPEC]
    assert len(set(x.tobytes() for x in seq))==5
    assert np.array_equal(np.flatnonzero((seq[0]!=seq[1]).any(1)),[1,2,3])
    assert np.array_equal(np.flatnonzero((seq[1]!=seq[2]).any(1)),np.arange(18,30))
    assert np.array_equal(seq[3][:,1],-seq[4][:,1]) and seq[3][4,1]==-.31
    return True
