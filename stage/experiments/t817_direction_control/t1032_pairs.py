"""16 layouts crossed with two sides and four futures, no outcome-conditioned or model-conditioned actions."""
import numpy as np
import t988_pairs as codec
from t988_pairs import balanced,load,loc,store,view,counts,STATE,SCALE,BINS,LOC,configure,prefix
from t952_trial import fixed,base,guard,read
import t990_confirm as check
OUT=codec.OUT=fixed.RUNS/'t1032_factor'
N=codec.N=128
BINS['center'],LOC['center']=balanced(N)
ALT='379cfb85e47e5ecf3d074302b096f8dee7044bcdefe806f5ebead58791b600e1'
AXES=('drive','steer')
SINGLE=['base','advance']
MULTI=['unbraked']
SPEC=SINGLE+MULTI
def policy(i):return (STATE,ALT)[(i//8)%2]
def centers():return [(f'L{i:02d}','center',dict(seed=None,sha=policy(i),fork=None)) for i in range(N)]
def perturb(cfg):
    eps=np.zeros((84,2))
    if cfg['fork'] is None:return eps
    name=cfg['name'];k=1 if name in ('advance','unbraked') else 4
    assert name in SPEC and cfg['fork']==k
    eps[k:18,0]=.4
    if name!='unbraked':eps[18:30,0]=-.4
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
        guard();ep=loc('measure',i*2);d=read(ep/'DONE.json')
        assert d['key']==f'L{i:02d}' and d['arm']=='base'
        if i%8>=2:continue
        other=loc('measure',2*(i^1));d2=read(other/'DONE.json')
        assert d2['key']==f'L{i^1:02d}' and d2['arm']=='base'
        for r,w in [(ep,d),(other,d2)]:
            assert fixed.sha(r/'trace.npz')==w['hashes']['trace.npz']
            assert fixed.sha(r/'means.npy')==w['hashes']['means.npy']
        rows.append([i,base.pin(ep),base.pin(other)])
    assert len(rows)==32
    return dict(rows=rows,n=len(rows),clones=32*12*1400,measure_sha=fixed.sha(OUT/'measure/RESULT.json'))
def row(key,arm,cfg,r,mu,latent,z,a,g,gap,contact,cold,q,source):
    j=cfg['fork'];goal=r['outcome']=='arrival'
    out=dict(key=key,arm=arm,goal=goal,clear=bool(goal and min(gap)>=.05),outcome=r['outcome'],
        gap=gap,steps=len(a),decisions=len(mu),contact=contact,stopped=r['stopped_hit'],source=base.pin(source))
    assert len(mu)>=14 and np.array_equal(mu+perturb(cfg)[:len(mu)],latent)
    assert arm==cfg.get('name','center')
    return dict(**out,k=j,prefix=prefix(z,a,g,mu,1),prefix4=prefix(z,a,g,mu,4),mu=mu[:30].tolist())
def analyze(rows,q,cold):
    assert len(rows)==N*4
    by={a:counts([r for r in rows if r['arm']==a]) for a in ['center']+SPEC}
    assert all(v['n']==N for v in by.values())
    for i,(key,_,_) in enumerate(centers()):
        cur=[rows[i],*rows[N+2*i:N+2*i+2],rows[3*N+i]]
        assert [r['arm'] for r in cur]==['center']+SPEC and all(r['key']==key and r['prefix']==cur[0]['prefix'] for r in cur)
        assert cur[1]['prefix4']==cur[0]['prefix4']
        if i%8<2:
            ep=loc('sequence',i)
            assert (ep/'clone_steps.u8').read_bytes()==b'1'*(12*1400)
            _,_,g=load(loc('measure',2*i))
            with np.load(ep/'replay.npz',allow_pickle=False) as z:
                assert np.max(abs(g[1:1401][:,[0,1,7,9,11,12]]-z['series'][0]))<=1.e-9
    return dict(totals=counts(rows),by_arm=by,support=dict(passed=True,paired=N,matched=32))
def synthetic():
    seq=[perturb(dict(fork=1 if k in ('advance','unbraked') else 4,name=k)) for k in SPEC]
    assert len(set(x.tobytes() for x in seq))==3
    assert np.array_equal(np.flatnonzero((seq[0]!=seq[1]).any(1)),[1,2,3])
    assert np.array_equal(np.flatnonzero((seq[1]!=seq[2]).any(1)),np.arange(18,30))
    return True
