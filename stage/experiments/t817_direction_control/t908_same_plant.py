"""Bounded Stage-port comparison. The sole controller is MIT's frozen CADRLPolicy."""
from pathlib import Path
from unittest.mock import patch
from collections import Counter
import fcntl,hashlib,os,sys,time,math
import numpy as np
import t906_author as auth
import t905_panel as t
from t905_panel import fixed,base,core,read,write,leases,side
import t899_mit as mit

ENTRY=Path(__file__).resolve()
PROTOCOL=base.DOC/'T908_SAME_PLANT_PROTOCOL.md'
PRE=base.DOC/'T908_PREFLIGHT.json'
DESIGN=base.DOC/'T908_DESIGN.json'
OUT=fixed.RUNS/'t908_same_plant'
NAMES=['t908_same_plant_00','t908_same_plant_01']
PROOF=base.BASE/'t899_mit_reset_recovery/RESULT.json'
KEYS=[f'A{i}_source' for i in range(8)]
COLLECT=base.collect
assert __debug__

def prepare():
    assert not any((base.BASE/n).exists() or fixed.authorization(n).exists() for n in NAMES)
    assert not OUT.exists() and not PRE.exists() and not DESIGN.exists()
    d=read(mit.DESIGN)
    leases.verify_inputs(d)
    files=[ENTRY,PROTOCOL,auth.HERE,auth.WHL,auth.AUTH,auth.RUN,mit.ENTRY,mit.DESIGN,t.ENTRY,side.DESIGN,
           PROOF,auth.OUT/'first/ZERO.json',auth.OUT/'CHECKED_RESULTS.json',auth.PRIOR/'CHECKED_RESULTS.json']
    for p in [auth.OUT/'LOCAL_READBACK.json',auth.PRIOR/'LOCAL_READBACK.json',fixed.RUNS/'t907_start/LOCAL_READBACK.json',
              fixed.RUNS/'t907_start/RECOVERY_READBACK.json']:
        t.check_receipt(p)
        files.append(p)
    assert not read(fixed.RUNS/'t907_start/CHECKED_RESULTS.json')['passed']
    pins=dict(d['inputs'])
    for f in files:pins[base.pin(f)]=fixed.sha(f)
    cards={k:d['cards'][k] for k in KEYS}
    assert sum(c['limit'] for c in cards.values())==306669
    assert core.fit()==d['identity']['calibration']
    identity=hashlib.sha256((fixed.sha(ENTRY)+fixed.sha(auth.HERE)+auth.NET_SHA+fixed.sha(PROTOCOL)).encode()).hexdigest()
    write(PRE,dict(inputs=pins,policy=identity,cards=cards,cal=core.fit(),physics=0,optimizer=0))
    OUT.mkdir()

def load(work):
    os.environ.update(MPLBACKEND='Agg',MPLCONFIGDIR=str(work/'mpl'),TMPDIR=str(work))
    return auth.bootstrap()[0]

def turn(v,angle):
    if abs(v)<1e-5:return .11*np.sign(angle)
    if v*angle<0:return max(-np.pi,min(np.pi,-v+angle))
    return np.sign(v)*max(0.,abs(v)-.1)

class Port:
    def __init__(self,L,case,j,spec):
        self.L=L
        self.key=j['task']
        self.idx=KEYS.index(self.key)
        self.card=spec['cards'][self.key]
        self.ident=spec['policy']
        self.cal=spec['cal']
        pair=np.array(self.card['original'])
        self.env=case(pair,self.idx)
        self.ego,self.other=self.env.agents
        self.cfg=sys.modules['gym_collision_avoidance.envs'].Config
        self.cfg.DT=.1
        zero=read(auth.OUT/'first/ZERO.json')[self.idx]
        assert self.env.meta==zero['meta'] and auth.actions(self.env).tolist()==zero['action']
        self.cfg.DT=.2
        self.ego.radius=side.RADIUS
        self.reset_noise()
    def phash(self):return self.ident
    def reset_noise(self):
        self.tape=[]
        for a in self.env.agents:
            a.turning_dir=0.
            a.past_global_velocities.fill(0.)
            a.vel_global_frame.fill(0.)
    def command(self,pose,k):
        a,b=self.env.agents
        motion=self.card['motion']
        xy=mit.xy(motion,k*100)
        if k:
            for agent,x,yaw in ((a,pose[:2],pose[2]),(b,xy,b.heading_global_frame)):
                agent.vel_global_frame=(x-agent.pos_global_frame)/.2
                agent._store_past_velocities()
                agent.turning_dir=turn(agent.turning_dir,yaw)
        a.pos_global_frame=pose[:2].copy()
        a.heading_global_frame=pose[2]
        b.pos_global_frame=xy
        a.dynamics_model.update_ego_frame()
        b.dynamics_model.update_ego_frame()
        u=np.asarray(a.policy.find_next_action({},self.env.agents,0),dtype=np.float32)
        assert np.isfinite(u).all() and 0<=u[0]<=a.pref_speed+1e-6
        speed=.12*float(u[0])/a.pref_speed
        drive=(speed-self.cal['intercept'])/self.cal['slope']
        steer=float(u[1])/(.2*speed*self.cal['gain']) if speed else 0.
        raw=np.array([drive,steer],dtype=np.float64)
        if sys.argv[1]=='audit':
            assert abs(raw[0]*self.cal['slope']+self.cal['intercept']-speed)<1e-12
            assert (not speed and not steer) or abs(.2*speed*self.cal['gain']*steer-float(u[1]))<1e-12
            if k:
                np.testing.assert_allclose(a.vel_global_frame,np.diff(self.poses[k-1:k+1,:2],axis=0)[0]*5,rtol=0,atol=1e-12)
                centers=mit.positions(motion,np.arange(max(0,k-2),k+1)*100)
                np.testing.assert_allclose(b.past_global_velocities[:min(2,k)],np.diff(centers,axis=0)[::-1]*5,rtol=0,atol=1e-12)
        return u,raw,raw.clip(-1,1).astype('f4')
    def step(self,packet,hidden):
        k=len(self.tape)
        pose=self.poses[k] if hasattr(self,'poses') else np.asarray(self.session.env._pose()[:3])
        u,raw,cmd=self.command(pose,k)
        self.tape.append(dict(locations=u,raw_actions=raw))
        return self.L.torch.from_numpy(cmd[None]),None,None,None

def probe(case,j,spec):
    q=Port(None,case,j,spec)
    pose=read(PROOF)['checks'][j['task']]['actual_execution_pose']
    values=q.command(np.array(pose),0)
    return dict(policy=q.phash(),task=j['task'],values=[v.tolist() for v in values])

def preflight(role):
    started=time.monotonic()
    d=read(PRE)
    leases.verify_inputs(d)
    work=OUT/role
    work.mkdir()
    case=load(work)
    results=[]
    for k in KEYS:
        t.guard()
        results.append(probe(case,dict(task=k),d))
    assert time.monotonic()-started<180
    write(work/'ZERO.json',results)
    if role=='cold':
        assert results==read(OUT/'first/ZERO.json')
        t.receipt([ENTRY,PRE,PROTOCOL,OUT/'first/ZERO.json',work/'ZERO.json'],OUT/'PREFLIGHT_READBACK.json')
        pins=dict(d['inputs'])
        for f in [PRE,OUT/'first/ZERO.json',work/'ZERO.json',OUT/'PREFLIGHT_READBACK.json']:pins[base.pin(f)]=fixed.sha(f)
        jobs=[dict(task=k,arm='SA_CADRL_port',environment='dynamic',seed=None,limit=d['cards'][k]['limit']) for k in KEYS]
        write(DESIGN,dict(inputs=pins,cards=d['cards'],roots={},policy=d['policy'],cal=d['cal'],order=NAMES,
              blocks={n:jobs[4*i:4*i+4] for i,n in enumerate(NAMES)},proof={p['task']:p for p in results}))
    print(role,'PASS',flush=True)

def collect(s,q,*args):
    q.session=s
    return COLLECT(s,q,*args)

def review(L,q,j,ep,*args):
    with np.load(ep/'trace.npz') as z:
        q.poses=z['poses']
        assert len(q.poses)==len(z['actions'])
        saturation=(np.abs(z['raw'])>1).sum(axis=0).tolist()
        first=[z[k][0].tolist() for k in ('location','raw','actions')]
    assert first==read(DESIGN)['proof'][j['task']]['values']
    return dict(core.trial.evaluation_review(L,q,j,ep,*args),saturation=saturation,decisions=len(q.poses))

def paired(n):
    folder=base.BASE/n
    d=read(DESIGN)
    expected=read(PROOF)['checks']
    for i,j in enumerate(d['blocks'][n]):
        ready=read(folder/f'READY_{8+i}.json')
        assert ready['resets'][str(i)]==expected[j['task']] and not ready['steps']
        assert read(folder/f'PROOF_{8+i}.json')==dict(pid=ready['pid'],record=d['proof'][j['task']])
        assert read(fixed.authorization(n))['row_ids'][i]==t.row_id(n,i,j)

def check(n):
    a,p=side.checked(base.BASE/n)
    leases.verify_inputs(read(fixed.authorization(n)))
    d=read(DESIGN)
    paired(n)
    t.complete(a,p,d['blocks'][n])
    for i,r in enumerate(a['rows']):
        j=d['blocks'][n][i]
        assert read(base.BASE/n/f'ATTEMPT_{i:02d}.json')==dict(id=t.row_id(n,i,j),policy=d['policy'],spec=j)
        assert r['policy']==d['policy']
    return a

def run(mode,args):
    d=read(DESIGN)
    core.NAMES=NAMES
    core.configure()
    base.ENTRY=leases.ENTRY=ENTRY
    base.DESIGN=DESIGN
    leases.checked_mask=side.recovery.mask_snapshot
    base.open_session=mit.opened
    base.window.BLOCKS=['mit']
    base.window.configuration=lambda b:(None,[dict(id=k,motion=v['motion']) for k,v in d['cards'].items()])
    base.window.motion_xy,base.window.positions,base.window.phase_checks=mit.xy,mit.positions,mit.checks
    if mode=='execute':
        for n in NAMES:
            t.guard()
            assert not (base.BASE/n).exists() and not fixed.authorization(n).exists()
            base.execute(n)
            print(n,[r['outcome'] for r in check(n)['rows']],flush=True)
        return
    n=args[0]
    assert n in NAMES
    if mode=='supervise':
        original=fixed.base.write
        def checked(path,data):
            if path.name=='GO.json':paired(n)
            original(path,data)
        with patch.object(fixed.base,'write',checked):sys.exit(leases.supervise(n))
    folder=base.BASE/n
    work=folder/('policy_'+(args[1] if mode=='worker' else 'audit'))
    work.mkdir()
    case=load(work)
    def model(L,j,full=False):
        assert not full
        z=probe(case,j,d)
        assert z==d['proof'][j['task']]
        if mode=='worker':write(folder/f'PROOF_{args[1]}.json',dict(pid=os.getpid(),record=z))
        return (Port(L,case,j,d),)
    base.model=model
    base.source_model=lambda n,j:j
    base.collect=collect
    if mode=='worker':
        with patch.object(base,'DYNAMIC',[n]):base.worker(n,int(args[1]),int(args[2]),float(args[3]))
    elif mode=='audit':
        paired(n)
        with patch.object(base,'review_episode',review):base.audit(n,int(args[1]))
    else:raise ValueError(mode)

def report():
    d=read(DESIGN)
    files=[ENTRY,PROTOCOL,PRE,DESIGN,OUT/'PREFLIGHT_READBACK.json',auth.OUT/'LOCAL_READBACK.json']
    rows=[]
    refs=read(auth.OUT/'CHECKED_RESULTS.json')['rows']
    for n in NAMES:
        a=check(n)
        files.append(base.BASE/n/'LOCAL_READBACK.json')
        for i,r in enumerate(a['rows']):
            ref=refs[len(rows)]
            assert ref['task']==r['task']
            ep=base.BASE/n/f'roll_{i}/ep_00'
            prior=fixed.ROOT/ref['stage_trace']
            with np.load(ep/'trace.npz') as x,np.load(prior) as y:
                for key in ('initial','scene','goal'):base.equal(x[key],y[key])
                base.equal(x['states'][0],y['states'][0])
            xy,old=[np.fromfile(f,dtype='<f8').reshape(-1,9) for f in [ep/'physics.f64',prior.with_name('physics.f64')]]
            m=min(len(xy),len(old))
            base.equal(xy[:m,7:],old[:m,7:])
            rows.append(dict(r,stage=ref['stage'],author=ref['author'],trace=base.pin(ep/'trace.npz'),original=ref['stage_trace']))
    assert [r['task'] for r in rows]==KEYS
    result=dict(state='CHECKED',rows=rows,measured=8,missing=0,physics=sum(r['steps'] for r in rows),
        counts={k:dict(Counter(r[k] for r in rows)) for k in ('outcome','stage','author')},remote_readback=False)
    write(OUT/'CHECKED_RESULTS.json',result)
    t.receipt(files+[OUT/'CHECKED_RESULTS.json'],OUT/'LOCAL_READBACK.json')
    print(result['counts'],flush=True)

if __name__=='__main__':
    mode,*args=sys.argv[1:]
    if mode in ('prepare','first','cold','report'):
        with (fixed.RUNS/'.stage_writer.lock').open('a+b') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            t.guard()
            if mode in ('first','cold'):preflight(mode)
            else:dict(prepare=prepare,report=report)[mode]()
    else:run(mode,args)
