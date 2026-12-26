"""I: 64 independent layouts, no outcome-conditioned or model-conditioned actions."""
import numpy as np
import t988_pairs as codec
from t988_pairs import balanced,load,loc,store,view,counts,STATE,SCALE,BINS,LOC,configure,prefix
from t952_trial import fixed,base,guard,read
import t990_confirm as check
OUT=codec.OUT=fixed.RUNS/'t1029_matched'
N=codec.N=64
BINS['center'],LOC['center']=balanced(N)
ALT='379cfb85e47e5ecf3d074302b096f8dee7044bcdefe806f5ebead58791b600e1'
AXES=('drive','steer')
SINGLE=['drive','match_minus','match_plus']
MULTI=['sustain','return','pair_minus','pair_plus']
SPEC=SINGLE+MULTI
def policy(i):return (STATE,ALT)[(i//2)%2]
def centers():return [(f'L{i:02d}','center',dict(seed=None,sha=policy(i),fork=None)) for i in range(N)]
def perturb(cfg):
    eps=np.zeros((84,2))
    if cfg['fork'] is None:return eps
    name=cfg['name']
    if name in SINGLE:eps[4]=cfg['delta']
    else:
        assert name in MULTI
        eps[4:18,0]=.40
        if name!='sustain':eps[18:30,0]=-.40
        if name.startswith('pair_'):eps[4,1]=.31 if name.endswith('plus') else -.31
    return eps
def schedule(d,cold=False):
    items=[];sequence=[];pins=[]
    for i,(key,_,_) in enumerate(centers()):
        guard()
        ep=loc('center',i);r=read(ep/'DONE.json')
        assert r['key']==key and r['steps']>=500
        assert (ep/'clone_steps.u8').read_bytes()==b'1'*3200
        f=ep/'clone.npz';sha=fixed.sha(f);assert sha==r['hashes'][f.name];pins.append(sha)
        with np.load(f,allow_pickle=False) as z:
            match=z['match'];assert match.shape==(2,4)
            assert np.array_equal(match[:,:2],z['design'][[19,31],:2])
        for j,arm in enumerate(SPEC):
            delta=[.4,0.] if j==0 else match[j-1,:2].tolist() if j<=2 else None
            (items if j<3 else sequence).append([key,arm,dict(seed=None,sha=policy(i),fork=4,name=arm,delta=delta)])
    return dict(items=items,sequence=sequence,calibration=pins,bins=balanced(len(items))[0],seq_bins=balanced(len(sequence))[0],
        center_sha=fixed.sha(OUT/'center/RESULT.json'))
def configure(q):
    codec.configure(q)
    BINS['sequence'],LOC['sequence']=balanced(len(q['sequence']))
    assert BINS['sequence']==q['seq_bins']
def match_check(q):
    configure(q)
    rows=[]
    for i in range(N):
        guard();ep=loc('center',i)
        with np.load(ep/'clone.npz',allow_pickle=False) as z:series=z['series'];br=z['match'][:,2].astype(bool)
        allg=[];diff=[]
        for role,j,num in [('center',i,0),('measure',3*i,7),('measure',3*i+1,19),('measure',3*i+2,31)]:
            _,_,g=load(loc(role,j))
            assert len(g)>500
            allg.append(g[400:501,:2])
            diff.append(float(abs(g[401:501,:2]-series[num,:,:2]).max()))
        errors=[float(v[-1,0]-allg[1][-1,0]) for v in allg[2:]]
        rows.append(dict(i=i,clone_error=diff,dx=errors,bracket=br.tolist(),matched=bool(all(br) and max(map(abs,errors))<=.0001)))
    return dict(rows=rows,n=sum(r['matched'] for r in rows),clones=64*3200,measure_sha=fixed.sha(OUT/'measure/RESULT.json'))
def row(key,arm,cfg,r,mu,latent,z,a,g,gap,contact,cold,q,source):
    j=cfg['fork'];goal=r['outcome']=='arrival'
    out=dict(key=key,arm=arm,goal=goal,clear=bool(goal and min(gap)>=.05),outcome=r['outcome'],
        gap=gap,steps=len(a),decisions=len(mu),contact=contact,stopped=r['stopped_hit'],source=base.pin(source))
    assert len(mu)>4 and np.array_equal(mu+perturb(cfg)[:len(mu)],latent)
    assert arm==cfg.get('name','center')
    p=prefix(z,a,g,mu,4)
    return dict(**out,k=j,prefix=p,mu=mu[4:min(30,len(mu))].tolist(),action=z['actions'][4].tolist(),prefix_min=float(g[:401,20:23].min()))
def analyze(rows,q,cold):
    assert len(rows)==N*8
    by={a:counts([r for r in rows if r['arm']==a]) for a in ['center']+SPEC}
    assert all(v['n']==N for v in by.values())
    for i,(key,_,_) in enumerate(centers()):
        cur=[rows[i],*rows[N+3*i:N+3*i+3],*rows[4*N+4*i:4*N+4*i+4]]
        assert [r['arm'] for r in cur]==['center']+SPEC and all(r['key']==key and r['prefix']==cur[0]['prefix'] for r in cur)
    match=read(OUT/'matched/RESULT.json')
    return dict(totals=counts(rows),by_arm=by,support=dict(passed=bool(match['n']>=.9*N),paired=N,matched=match['n']))
def synthetic():
    assert len(set(SPEC))==7 and N==64
    for name in MULTI:
        v=perturb(dict(fork=4,name=name))
        assert np.all(v[:4]==0) and np.all(v[30:]==0) and np.all(v[4:18,0]==.4)
        assert (v[18:30,0]==(0 if name=='sustain' else -.4)).all()
    return True
