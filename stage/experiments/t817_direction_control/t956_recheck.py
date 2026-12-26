"""T956 trajectory ledger, paired gradient and cold replay in an independent process."""
import sys,time,math
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np

def metrics(a,z,g,c,cold=False):
    n=len(a)
    times=g[:,0].astype(int)
    gaps=g[:,21]
    k0=np.arange(0,n,100)
    # Actual subsequent motion, sampled 20 Hz, including a terminal sample.
    # Penalize both the peak and cumulative exposure, with a drive-dependent term.
    left=np.searchsorted(times,k0,side='right')
    right=np.searchsorted(times,k0+500,side='right')
    if cold:
        worst=[min(gaps[(times>k)&(times<=k+500)]) for k in k0]
    else:
        worst=[min(gaps[i:j]) for i,j in zip(left,right)]
    short=np.clip((.08-np.asarray(worst))/.08,0.,1.)
    drive=(z['actions'][:,0].astype(float)+1.)*.5
    burden=float(np.sum(short*(.5+.5*drive**2))*.2)
    if cold:
        alt=math.fsum(max(0.,min(1.,1.-q/.08))*(1.+v*v)*.1 for q,v in zip(worst,drive))
        assert abs(alt-burden)<1e-10
    stopped_hit=bool(a[-1,3] and n>500 and math.dist(a[-1,:2],a[-501,:2])<.025)
    stopped=float(.2*sum(math.dist(a[k,:2],a[k-500,:2])<.025 for k in range(500,n,100)))
    bad=bool(a[-1,3] or a[-1,6])
    arrived=bool(a[-1,4] and not bad)
    ret=float((1. if arrived else -1. if bad else -.5)-.1*n/c['limit']-.012*stopped)
    cost=float(.6*short.max()+.18*burden+.8*stopped_hit)
    j=int(gaps.argmin())
    detail=dict(min_gap=float(gaps[j]),gap_step=int(times[j]),body=int(g[j,22]),obstacle=int(g[j,23]),
                stopped_hit=stopped_hit,stopped_s=stopped,burden=burden,reward=ret,cost=cost)
    if c['kind']=='wall':
        dx=a[:,:2]-c['pose'][:2]
        co,si=math.cos(c['pose'][2]),math.sin(c['pose'][2])
        f=dx@np.array([co,si]);y=dx@np.array([-si,co])
        ids=np.flatnonzero(f>=.20)
        lat=None
        if len(ids):
            i=int(ids[0]);lat=float(np.interp(.2,f[i-1:i+1],y[i-1:i+1]))
        detail.update(lateral_20=lat,forward=float(f[-1]))
    return detail

def episode(m,d,role,j,row,zero,L,ctx,fit):
    key,arm=d['jobs'][role][j];c=d['cards'][key]
    slot=f'{role}/slot{j%16}'
    ep=m.OUT/slot/str(j//16)
    assert row==m.end(slot)[str(j//16)]==m.read(ep/'DONE.json')
    assert (row['key'],row['arm'])==(key,arm)
    assert m.read(ep/'ATTEMPT.json')==dict(key=key,arm=arm,cap=c['limit'])
    assert set(row['hashes'])=={'trace.npz','steps.u8','physics.f64','ATTEMPT.json','surface.npy'}
    for name,h in row['hashes'].items():assert m.fixed.sha(ep/name)==h
    with np.load(ep/'trace.npz',allow_pickle=False) as f:z=dict(f)
    a=np.fromfile(ep/'physics.f64','<f8').reshape(-1,17);n=len(a)
    assert n==row['steps'] and 0<n<=c['limit'] and (ep/'steps.u8').read_bytes()==b'1'*n
    assert row['seconds']==n*.002 and np.isfinite(a).all()
    assert not a[:-1,3:7].any() and np.array_equal(a[-1,3:7],z['flags'])
    assert np.array_equal(a[:,6],np.abs(a[:,:2]).max(axis=1)>7.5) and bool(a[-1,5])==(n==c['limit'])
    assert np.array_equal(a[:,4],np.linalg.norm(a[:,:2]-z['goal'],axis=1)<=.20)
    assert bool(a[-1,3])==bool(row['contacts']) and set(row['contacts'])<=set([m.WALL] if c['kind']=='wall' else m.p.NAMES[:3])
    assert np.array_equal(a[-1,:3],z['last']) and np.array_equal(z['poses'][1:],a[99:-1:100,:3])
    assert len(z['states'])==len(z['actions'])==len(z['poses'])==row['decisions']==(n+99)//100
    assert np.array_equal(z['actions'][:-1],z['states'][1:,117:119])
    assert np.isfinite(z['states']).all() and np.max(abs(z['actions']))<=1.
    v=zero[key]
    if arm=='ref':assert z['actions'][0].tolist()==v['first']
    assert z['poses'][0].tolist()==v['reset']['actual_execution_pose']
    for k,val in m.fixed.reset_values(z['states'][0],z['initial'],v['reset']['scene_sha256'],z['goal']).items():
        assert v['reset'][k]==val
    assert row['outcome']==next(v for v,k in [('collision',3),('boundary',6),('arrival',4),('timeout',5)] if a[-1,k])
    h,centers=m.motion(c)
    np.testing.assert_array_equal(a[:,7:],centers[1:n+1].reshape(n,10))
    u,b=np.nonzero(z['ids']>=0);who=z['ids'][u,b];pos=z['poses'][u]
    assert len(set(who.tolist()))==row['seen']
    ang=pos[:,2]+m.l.policy.ANG[b]
    rays=pos[:,:2]+.48*np.c_[np.cos(pos[:,2]),np.sin(pos[:,2])]+6*z['states'][u,b,None]*np.c_[np.cos(ang),np.sin(ang)]
    np.testing.assert_allclose(np.linalg.norm(rays-centers[u*100,who],axis=1),h[0,who,4],atol=5e-6,rtol=0)
    g=np.load(ep/'surface.npy',allow_pickle=False)
    assert np.array_equal(g[:,0],np.unique(np.r_[np.arange(0,n+1,m.STRIDE),n])) and g.shape[1]==24
    assert np.array_equal(g[1:,1:3],a[g[1:,0].astype(int)-1,:2]) and np.isfinite(g).all()
    assert g[0,21:].tolist()==v['surface']
    result={k:row[k] for k in ('key','arm','outcome','steps','contacts','decisions','seen')}
    result.update(metrics(a,z,g,c,ctx is not None))
    if ctx:
        mj,model,data=ctx
        m.layout(model,c,h)
        place=m.p.fixture(model,[model.geom(n).id for n in m.p.NAMES],centers)
        pairs=m.pairs(model,c)
        checkpoints=set(range(0,len(g),4))|{len(g)-1,int(g[:,21].argmin()),len(g)//2}
        for ix in sorted(checkpoints):
            m.guard()
            place(int(g[ix,0]))
            actual=m.snapshot(mj,model,data,pairs,g[ix,1:21],True)
            np.testing.assert_allclose(actual[0],g[ix,21],atol=2.e-8,rtol=0.)
        cfg=dict(theta=d['theta'],gain=d['gain'],w=m.weights(d,key,arm,fit))
        actor=m.Actor(L,arm,None,None,cfg)
        for k,x in enumerate(z['states']):
            m.guard()
            got=actor.command(k,x,None,None)
            assert np.array_equal(got,z['actions'][k]),(key,arm,k)
        original=np.asarray(actor.q.base956)
        # T786 stores float64 locations, emits a clipped float32 actuator command.
        if arm=='ref':
            assert np.array_equal(original.astype('f4'),z['actions'])
            prior=m.old.Actor(L,'ref',None,None,cfg)
            for k,x in enumerate(z['states']):
                m.guard()
                assert np.array_equal(prior.command(k,x,None,None),z['actions'][k])
            result.update(location_dtype=str(original.dtype),
                max_cast_delta=float(np.max(abs(original-z['actions']))))
        original=original.astype('f4')
        # Recompute a causal prefix with a fresh tracker and no future observations.
        track=m.policy.parent.tr.Memory();context=m.policy.Context()
        for k,x in enumerate(z['states'][:max(1,len(z['states'])//2)]):
            track.read(x)
            assert np.array_equal(context.read(x,track),actor.q.context956.history[k])
        result.update(rechecked=len(checkpoints),changed=np.count_nonzero(original!=z['actions'],axis=0).tolist())
    return result,z

def summary(rows):
    out={}
    for r in rows:
        name=r['key'][:2]+'_'+r['arm']
        g=out.setdefault(name,dict(n=0,arrival=0,collision=0,boundary=0,timeout=0,stopped=0,gap5=0,steps=0))
        g['n']+=1;g[r['outcome']]+=1;g['steps']+=r['steps'];g['stopped']+=int(r['stopped_hit'])
        g['gap5']+=int(r['outcome']=='arrival' and r['min_gap']>=.05)
    return out

def learn(m,d,rows,cold):
    rr={(r['key'],r['arm']):r for r in rows}
    assert len(rr)==112 and all(k[0]=='T' for k,a in rr)
    grad={};coef={};contrast={}
    for family,mask in [('TW',[0,1,4,5]),('TP',[2,3,6,7])]:
        vectors=[];returns=[];costs=[];different=0;solved=set();seen=set();channels=np.zeros(2,int)
        for key in sorted(d['noise']):
            if not key.startswith(family):continue
            for j,u in enumerate(d['noise'][key]):
                a,b=[rr[key,sign+str(j)] for sign in '+-']
                returns.append(a['reward']-b['reward']);costs.append(a['cost']-b['cost'])
                vectors.append(np.array(u)[mask])
                different+=int(a['outcome']!=b['outcome'])
                channels+=a['paired_channels']
                for r in (a,b):
                    seen.add(r['outcome'])
                    if r['outcome']=='arrival':solved.add(key)
        assert len(returns)==24
        contrast[family]=dict(opposite_outcomes=different,solved=len(solved),outcomes=sorted(seen),
            different_costs=sum(abs(v)>1.e-10 for v in costs),changed_channels=channels.tolist())
        for tag,lam in [('return',0.),('safety',1.)]:
            delta=np.array(returns)-lam*np.array(costs)
            g=(delta@np.array(vectors))/(48*d['sigma'])
            if cold:
                independent=[math.fsum(float(a-lam*b)*float(u[i]) for a,b,u in zip(returns,costs,vectors))/(48*d['sigma']) for i in range(4)]
                np.testing.assert_allclose(g,independent,rtol=0.,atol=1e-12)
            grad.setdefault(tag,np.zeros(8))[mask]=g
            coef.setdefault(tag,np.zeros(8))[mask]=.53*g/(.16+np.linalg.norm(g))
    feasible=all(v['solved']>=2 and v['different_costs']>=2 and min(v['changed_channels'])>=2 for v in contrast.values())
    feasible=bool(feasible and np.isfinite(list(grad.values())).all() and np.linalg.norm(grad['safety']-grad['return'])>1.e-8)
    return dict(physics=sum(r['steps'] for r in rows),groups=summary(rows),contrast=contrast,feasible=feasible,
                gradients={k:v.tolist() for k,v in grad.items()},weights={k:v.tolist() for k,v in coef.items()} if feasible else {},
                actor_updates=2 if feasible else 0)

def evaluate(rows):
    groups=summary(rows);pairs=[]
    for key in sorted({r['key'] for r in rows}):
        by={r['arm']:r for r in rows if r['key']==key}
        assert set(by)=={'ref','return','safety'}
        pairs.append(dict(key=key,**{tag:r['outcome'] for tag,r in by.items()}))
    comparisons={}
    for alt in ('ref','return'):
        gained=[v['key'] for v in pairs if v[alt]!='arrival' and v['safety']=='arrival']
        lost=[v['key'] for v in pairs if v[alt]=='arrival' and v['safety']!='arrival']
        comparisons[alt]=dict(gained=gained,lost=lost)
    ok=True
    for family in ('HW','HP'):
        s=groups[family+'_safety'];b=groups[family+'_ref']
        ok &= (s['n']==8 and s['arrival']>=6 and s['collision']<=b['collision'] and
               s['gap5']>=b['gap5'] and s['stopped']<=b['stopped'] and not s['timeout']+s['boundary'])
    def totals(tag,k):return sum(groups[f+'_'+tag][k] for f in ('HW','HP'))
    for alt in comparisons:
        ok &= not comparisons[alt]['lost'] and bool(comparisons[alt]['gained'])
        ok &= totals('safety','collision')<totals(alt,'collision')
    return dict(groups=groups,pairs=pairs,comparisons=comparisons,eligible=bool(ok),physics=sum(r['steps'] for r in rows))

def collect(m,d,role,L,ctx,fit=None):
    meta=m.end(role);zero=m.end('verify')
    assert len(meta)==len(d['jobs'][role])
    indices=range(len(meta))
    result={};traces={}
    for j in (reversed(indices) if ctx else indices):
        m.guard()
        r,z=episode(m,d,role,j,meta[j],zero,L,ctx,fit)
        result[j]=r;traces[r['key'],r['arm']]=z
    rows=[result[j] for j in indices]
    assert sum(r['steps'] for r in rows)<=d['limits'][role]
    for r in rows:
        k,arm=r['key'],r['arm']
        a=traces[k,arm];b=traces[k,'-'+arm[1] if arm.startswith('+') else 'ref']
        n=min(len(a['actions']),len(b['actions']))
        diff=a['actions'][:n]!=b['actions'][:n]
        ix=np.flatnonzero(diff.any(axis=1))
        cut=int(ix[0]) if len(ix) else n-1
        assert np.array_equal(a['states'][:cut+1],b['states'][:cut+1])
        r.update(first_difference=int(ix[0]) if len(ix) else None,paired_channels=diff.any(axis=0).astype(int).tolist())
    return rows

def offline(m,work,d,role):
    if role=='fit':
        train=collect(m,d,'train',None,None)
        return learn(m,d,train,False)
    if role=='score':return evaluate(collect(m,d,'test',None,None,m.end('fit')))
    assert role=='audit' and m.end('zero')==m.end('verify')
    with ExitStack() as stack:
        L,N=m.l.bind(stack,work,14);sys.argv[1]='audit'
        m.fixed.base.frozen_native_setup.install(None)
        import mujoco as mj
        for name in ('mj_step','mj_step1','mj_step2'):stack.enter_context(patch.object(mj,name,m.base.core.forbid))
        m.guard();N.start(6,time.time()+1790);stack.callback(N.close)
        key='TW0';c=d['cards'][key];h,_=m.motion(c)
        with patch.object(m.p.sc,'layout',lambda model,card:m.layout(model,card,h)):
            session,_=m.p.sc.opened(d,key,N.worker,m.guard,work)
        stack.callback(session.close)
        ctx=mj,session.env.model,mj.MjData(session.env.model)
        train=collect(m,d,'train',L,ctx)
        fit=learn(m,d,train,True)
        assert fit==m.end('fit')
        rows=[];score=None
        if fit['feasible']:
            assert m.read(m.OUT/'test/FIT_SEAL.json')['fit']==m.fixed.sha(m.OUT/'fit/RESULT.json')
            rows=collect(m,d,'test',L,ctx,fit)
            score=evaluate(rows)
            assert score==m.end('score')
        else:assert not (m.OUT/'test').exists()
        for tag in (['train','test'] if rows else ['train']):
            for j,cpu in enumerate(m.smt.CPUS):
                assert m.read(m.OUT/tag/f'slot{j}/START.json')['cpu']==cpu
        return dict(state='AUDIT_PASS',missing=0,physics=sum(r['steps'] for r in train+rows),
                    actor_updates=fit['actor_updates'],optimizer=0,decision_replays=sum(r['decisions'] for r in train+rows),
                    geometry_rechecked=sum(r['rechecked'] for r in train+rows),eligible=bool(score and score['eligible']),
                    global_panel=False,crowd_case=False,fit=fit,score=score,train=train,test=rows)
