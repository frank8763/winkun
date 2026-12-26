"""T969. Fixed training-only action interventions. One externally scheduled run."""
import sys,time,os,fcntl,hashlib,math,random,collections
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
import t952_trial as ref
from t952_trial import base,cal,end,fixed,guard,l,leases,legacy,old,oldrun,p,pilot,read,sensor,smt,t,w,write
import t965_policy as net
HERE=Path(__file__).resolve()
CHAIN=HERE.with_name('t969_chain.sh')
PROTO=base.DOC/'T969_SCALE_PROTOCOL.md'
SOURCES=base.DOC/'T969_SCALE_SOURCES.md'
AUTH=base.DOC/'T969_SCALE_AUTHORIZATION.json'
PRIOR=base.DOC/'T968_PAIR_AUTHORIZATION.json'
OUT=fixed.RUNS/'t969_scale'
ROLES=['zero','verify','measure','score','audit','predict','review','close']
ACTIONS={'brake_minus':[-1.,-1.],'brake_plus':[-1.,1.],'drive_minus':[1.,-1.],'drive_plus':[1.,1.]}
GROUPS=['flank','cross_front','cross_back']
CAP=3200
START=1000
HOLD=900
for mod in (pilot,w,legacy,oldrun):
    mod.OUT=OUT;mod.AUTH=AUTH
p.CAP=CAP

import t969_analysis as analysis
import t967_readout as prior_fit
import traceback,shutil
def cards():
    u=random.Random(2026121509).uniform
    items={}
    for i in range(128):
        # Every stratum is present in each split. Each pair has a unique geometry.
        split='fit' if i<64 else ('calibrate' if i<96 else 'test')
        kind=GROUPS[0 if i%8<6 else 1+i%8-6]
        side=(-1)**((i//8)%2)
        parked=bool((i//16+i%2)%2)
        x,y=u(-4.3,-2.66),u(-2.2,2.1)
        dx=.080 if parked else .199
        goal=[x+u(1.74,2.01),y+u(-.13,.13)]
        r=u(.184,.196);r2=u(.181,.191)
        if kind=='flank':
            # A slow passer at the flank between the axles. Slight diagonal.
            px=u(.024,.037);py=side*(r+u(.342,.344))
            vx=u(.081,.086);vy=-side*u(.0067,.0075)
            sx=u(.842,.852);sy=side*(r2+u(.296,.308));wx=.003;wy=0.
        elif kind=='cross_front':
            px=.43+r+u(.125,.155);py=side*u(.493,.565)
            vx=0.;vy=-side*u(.26,.29)
            sx=-u(.505,.535);sy=-side*u(.64,.696);wx=0.;wy=side*u(.243,.265)
        else:
            px=-u(.442,.464);py=side*u(1.156,1.207)
            vx=0.;vy=-side*u(.25,.27)
            sx=.43+r2+u(.125,.165);sy=-side*u(.47,.57);wx=0.;wy=side*u(.26,.282)
        anchor=[[x+dx+px,y+py],[x+dx+sx,y+sy],[x+u(2.49,2.7),y-side*u(1.01,1.19)]]
        for tag,sign in [('a',1.),('b',-1.)]:
            velocity=[[sign*vx,sign*vy],[wx,wy],[.015,-side*.035]]
            org=(np.asarray(anchor)-2*np.asarray(velocity)).tolist()
            paths=[[[7.,a,b]] for a,b in velocity]
            items[f'P{i:03d}'+tag]=dict(pose=[x,y,0.],goal=goal,org=org,paths=paths,anchor=anchor,
              radii=[r,r2,.215],layout=kind,side=side,parked=parked,limit=CAP,split=split,pair=i,tag=tag)
    return items

def tracks(c):
    # Evaluate analytic motion about the common anchor; no position reset.
    h=np.zeros((1,5,5));h[0,:3,:2]=c['org'];h[0,:3,4]=c['radii']
    h[0,3:,:2]=[[39.,36.],[42.,36.]];h[0,3:,4]=.25
    a=np.tile(h[:,:,:2],(19001,1,1))
    vel=np.array([p[0][1:] for p in c['paths']])
    assert max(np.linalg.norm(vel,axis=1))<.32
    a[:,:3]=np.array(c['anchor'])+((np.minimum(np.arange(len(a)),3500)-1000)*.002)[:,None,None]*vel
    assert np.array_equal(a[0],h[0,:,:2]) and np.array_equal(a[1000,:3],c['anchor'])
    for i,j in [(0,1),(0,2),(1,2)]:assert np.linalg.norm(a[:,i]-a[:,j],axis=1).min()>sum(h[0,[i,j],4])
    return h,a
w.tracks=legacy.tracks=tracks
def jobs(d,role):
    assert role=='measure'
    return [(k,arm,dict(action=cmd,sha=d['policy'])) for arm,cmd in ACTIONS.items() for k in sorted(d['cards'])]

class Actor:
    def __init__(self,L,arm,model,card,cfg):
        self.ctrl=None;self.sat=[0,0];self.spin=0
        self.q=net.Policy(L.torch,None,None,CAP//100)
        self.sha=net.digest(net.export(self.q.net))
        self.action=None if arm=='T917' else cfg['action']
        if self.action is not None:assert self.action==ACTIONS[arm] and self.sha==cfg['sha']
        self.parked=card['parked'];self.hidden=None
    def command(self,k,x,pose,centers):
        assert k==len(self.q.draws)
        u=self.q.step(x)
        if k*100<START:return np.array([-1. if self.parked and k>=4 else 1.,0.],dtype='f4')
        if k*100==START:self.hidden=self.q.h.detach().numpy().copy()
        if k*100<START+HOLD:return np.asarray(self.action,dtype='f4')
        return u
legacy.Actor=w.Actor=oldrun.Actor=Actor
legacy.jobs=jobs

def measured(folder,s,arm,L,model,cfg,c,h,centers,preview,mj):
    saved={}
    step=s.native.step_checked
    def instrument(env,u):
        result=step(env,u)
        if s.steps+1==START:
            saved['integration']=base.ref_integration(s)
        return result
    class Observe(Actor):
        def command(self,k,x,pose,centers):
            action=super().command(k,x,pose,centers)
            if k*100==START:saved['hidden']=self.hidden
            return action
    with patch.object(s.native,'step_checked',instrument),patch.object(p,'Actor',Observe):
        row=sensor.measured(folder,s,arm,L,model,cfg,c,h,centers,preview,mj)
    if not preview:
        assert set(saved)=={'integration','hidden'}
        with (folder/'branch.npz').open('xb') as f:np.savez(f,**saved)
        row['hashes']['branch.npz']=fixed.sha(folder/'branch.npz')
    return row


def unpack(path,c,expected):
    n=(path/'steps.u8').stat().st_size
    a=np.zeros((n,17),dtype='<f8')
    a[:,:3]=np.fromfile(path/'pose.f64','<f8').reshape(n,3)
    with np.load(path/'trace.npz',allow_pickle=False) as f:a[-1,3:7]=f['flags']
    a[:,7:]=tracks(c)[1][1:n+1].reshape(n,10)
    assert hashlib.sha256(a.tobytes()).hexdigest()==expected
    return a

def compact(ep,c,row):
    a=np.fromfile(ep/'physics.f64','<f8').reshape(-1,17)
    raw=row['hashes'].pop('physics.f64')
    with (ep/'pose.f64').open('xb') as stream:stream.write(a[:,:3].tobytes())
    row['hashes']['pose.f64']=fixed.sha(ep/'pose.f64')
    row['full_physics_sha']=raw
    assert unpack(ep,c,raw).tobytes()==a.tobytes()
    (ep/'physics.f64').unlink()
def native(work,d,role,i=None):
    probe=role in ('zero','verify');result={}
    with ExitStack() as stack:
        L,N=l.bind(stack,work,pilot.CPU)
        fixed.base.frozen_native_setup.install(None)
        import mujoco as mj
        if probe:
            for f in ['mj_step','mj_step1','mj_step2']:stack.enter_context(patch.object(mj,f,base.core.forbid))
        stack.enter_context(patch.object(p,'Actor',Actor))
        guard();N.start(pilot.CPU-8,time.time()+1790);stack.callback(N.close)
        if probe:todo=[(k,'T917',dict(theta=2.)) for k in sorted(d['cards'])]
        else:
            plan=jobs(d,role);todo=[plan[j] for j in analysis.BINS[i]]
        for index,(key,arm,cal) in enumerate(todo):
            guard();c=d['cards'][key];h,centers=tracks(c)
            ep=work/str(index);ep.mkdir()
            write(ep/'ATTEMPT.json',dict(key=key,arm=arm,cal=cal,cap=0 if probe else p.CAP))
            with patch.object(p.sc,'layout',lambda model,c:p.layout(model,h)):
                s,v=p.sc.opened(d,key,N.worker,guard,ep)
            try:
                if not probe:assert v==end('verify')[key]['reset']
                row=measured(ep,s,arm,L,None,cal,c,h,centers,probe,mj)
                if probe:
                    assert 1<=row['seen']<=3
                    result[key]=dict(reset=v,**row)
                else:
                    row.update(key=key,cal=cal,**w.metrics(ep,c,row))
                    compact(ep,c,row);write(ep/'DONE.json',row);result[str(index)]=row
            finally:s.close()
        if role=='verify':assert result==end('zero')
        return result
def check(L,role,j,row,job,proof,d):
    key,arm,cal=job
    ep=OUT/role/f'slot{analysis.LOC[j][0]}'/str(analysis.LOC[j][1]);c=d['cards'][key]
    assert end(f'{role}/slot{analysis.LOC[j][0]}')[str(analysis.LOC[j][1])]==row==read(ep/'DONE.json')
    assert read(ep/'ATTEMPT.json')==dict(key=key,arm=arm,cal=cal,cap=p.CAP)
    assert (row['key'],row['arm'],row['cal'])==job
    for fn,h in row['hashes'].items():assert fixed.sha(ep/fn)==h
    with np.load(ep/'trace.npz') as f:z=dict(f)
    a=unpack(ep,c,row['full_physics_sha']);n=len(a)
    assert 0<n<=p.CAP and n==row['steps'] and n*.002==row['seconds'] and (ep/'steps.u8').read_bytes()==b'1'*n
    assert np.isfinite(a).all() and not a[:-1,3:7].any() and np.array_equal(a[-1,3:7],z['flags'])
    assert np.array_equal(np.abs(a[:,:2]).max(axis=1)>7.5,a[:,6]) and bool(a[-1,5])==(n==p.CAP)
    assert np.array_equal(np.linalg.norm(a[:,:2]-z['goal'],axis=1)<=.20,a[:,4])
    assert bool(a[-1,3])==bool(row['contacts']) and set(row['contacts'])<=set(p.NAMES[:3])
    assert np.array_equal(z['last'],a[-1,:3]) and np.array_equal(z['poses'][1:],a[99:-1:100,:3])
    assert len(z['actions'])==len(z['poses'])==len(z['states'])==row['decisions']==(n+99)//100
    v=proof[key]['reset']
    assert fixed.reset_values(z['states'][0],z['initial'],v['scene_sha256'],z['goal'])=={k:v[k] for k in ('scene_sha256','integration_sha256','initial120_sha256','goal_xy')}
    assert np.array_equal(z['poses'][0],v['actual_execution_pose']) and np.array_equal(z['states'][1:,117:119],z['actions'][:-1])
    assert row['outcome']==next(v for v,m in [('collision',3),('boundary',6),('arrival',4),('timeout',5)] if a[-1,m])
    h,centers=tracks(c)
    assert np.array_equal(centers[1:n+1].reshape(n,10),a[:,7:])
    u,b=np.nonzero(z['ids']>=0);who=z['ids'][u,b];pos=z['poses'][u]
    ang=pos[:,2]+l.policy.ANG[b]
    rays=pos[:,:2]+.48*np.c_[np.cos(pos[:,2]),np.sin(pos[:,2])]+6*z['states'][u,b,None]*np.c_[np.cos(ang),np.sin(ang)]
    np.testing.assert_allclose(np.linalg.norm(rays-centers[u*100,who],axis=1),h[0,who,4],atol=5e-6,rtol=0)
    assert set(who.tolist())<={0,1,2} and row['seen']==len(set(who.tolist()))
    q=Actor(L,arm,None,c,cal)
    for k,x in enumerate(z['states']):
        guard()
        assert np.array_equal(q.command(k,x,None,None),z['actions'][k])
    assert row['stopped_hit']==bool(row['contacts'] and math.dist(a[-1,:2],a[-501,:2])<.025)
    idx=np.arange(n);xy=a[:,:2]
    slow=(idx>=500)&(np.linalg.norm(xy-xy[np.maximum(0,idx-500)],axis=1)<.025)
    assert row['stopped_s']==float(slow.sum()*.002)
    return n,q,z,a

def register(dry):
    assert not OUT.exists() and not AUTH.exists()
    assert fixed.sha(PRIOR)=='33d2530cd1d74a03e697e81c3c28ea30846d4a11c28aca35c9580064e52406d1'
    prev=read(PRIOR);leases.verify_inputs(prev)
    inputs=[HERE,PROTO,SOURCES,CHAIN,PRIOR,Path(analysis.__file__),Path(prior_fit.__file__),
       base.DOC/'T969_SCALE_NOTE.md',base.DOC/'NEXT_AFTER_T968.md',base.DOC/'T968_PAIR_RESULTS.md',base.DOC/'T968_IDENTIFIABILITY_NOTE.md',
       HERE.with_name('t968_analysis.py'),HERE.with_name('t968_pair.py'),
       base.DOC/'T966_CONTROL_RESULTS.md',Path(net.__file__),Path(ref.__file__),HERE.with_name('t966_control.py')]
    for name in ('t968_pair','t968_report'):
        root=fixed.RUNS/name;receipt=root/'LOCAL_READBACK.json';t.check_receipt(receipt);inputs.append(receipt)
        for a in [*root.rglob('START.json'),*root.rglob('ROLE.json'),*root.rglob('start*.json')]:
            r=read(a);assert fixed.base.service.startticks(r['pid'])!=str(r['ticks'])
    assert fixed.base.service.startticks(882371)!='36032019'
    prior=fixed.RUNS/'t968_pair'
    assert len(list(prior.rglob('START.json')))==23
    a=read(prior/'audit/RESULT.json');b=read(prior/'review/RESULT.json')
    assert a['state']=='AUDIT_PASS' and a['quality'] and a['actor_updates']==0 and a['missing']==0
    assert b==read(prior/'predict/RESULT.json') and not b['passed'] and b['metrics']['history_cal']['retained']==24
    assert prev['policy']=='605d893890acf96a939f6841fb98d4fcded5309d6bb6239620b585ad08f8e9de'
    fresh=cards()
    assert len({tuple(c['pose']) for c in fresh.values()})==128 and len(fresh)==256
    for i in range(128):
        a,b=[fresh[f'P{i:03d}'+tag] for tag in 'ab']
        assert all(a[k]==b[k] for k in a if k not in ('org','paths','tag'))
        ha,ta=tracks(a);hb,tb=tracks(b)
        assert np.array_equal(ta[1000],tb[1000]) and np.array_equal(ta[:,1:],tb[:,1:])
        assert not np.array_equal(ta[0,0],tb[0,0])
        np.testing.assert_allclose(ta[:2001,0],tb[2000::-1,0],atol=1.e-14,rtol=0)
    extra=[base.DOC/('T'+n+'_AUTHORIZATION.json') for n in
        ['916_YIELD','917_RISK','920_PAIR','921_DELAY','923_WINDOW','924_JOINT','927_TRIO',
        '928_TRIAL','931_REFRESH','934_TRIAL','938_SPEEDCHECK','939_ESCAPE','942_DUAL','945_CLEAR',
        '948_LEAD','949_TRANSFER','951_CROSS','952_TRIAL','955_TRIAL','956_JOINT','957_RETURN','958_SPEED',
        '959_PAIRED','962_SWEEP','963_RISK','965_POLICY','966_CONTROL','968_PAIR']]

    d=l.y.provenance(fresh,extra);d['inputs'].update(prev['inputs'])
    for f in inputs:d['inputs'][base.pin(f)]=fixed.sha(f)
    d.update(policy=prev['policy'],roles=ROLES,actions=ACTIONS,resource=cal.resource(),cpus=smt.topology(),
       maximum=1024*CAP,cap=CAP,start=START,hold=HOLD,actor_updates=0,bytes_max=2**30,seed=2026121509,
       split=[64,32,32],readouts=11,refits_for_audit=11,folds=8,floor_m=analysis.EPS,boot_seed=969,bootstrap=10000,gpu_uuid=analysis.UUID,calibration_rank=30,preflight=analysis.test())
    plan=jobs(d,'measure')
    assert len(plan)==len(set((k,a) for k,a,_ in plan))==1024
    assert all(analysis.BINS[i][n]==j for j,(i,n) in analysis.LOC.items())
    assert [k for k,_,_ in plan[:256]]==[k for k,_,_ in plan[768:]]==sorted(fresh)
    d['slots']=analysis.BINS
    leases.verify_inputs(d)
    print('READY',len(d['inputs']),d['min_gap'],d['resource'],flush=True)
    if not dry:
        assert set(range(8,16))==leases.resource_sample()[0]
        write(AUTH,d);OUT.mkdir();print('REGISTERED',fixed.sha(AUTH),flush=True)
def collect(work,d,cold):
    with ExitStack() as stack:
        L,N=l.bind(stack,work,14);sys.argv[1]='audit'
        fixed.base.frozen_native_setup.install(None)
        import mujoco as mj
        for name in ('mj_step','mj_step1','mj_step2'):
            stack.enter_context(patch.object(mj,name,base.core.forbid))
        proof=end('verify');assert proof==end('zero')
        spec=jobs(d,'measure');rows=end('measure');geo=None
        if cold:
            N.start(6,time.time()+1790);stack.callback(N.close)
            first=spec[0][0];h,_=tracks(d['cards'][first])
            with patch.object(p.sc,'layout',lambda model,c:p.layout(model,h)):
                session,_=p.sc.opened(d,first,N.worker,guard,work)
            stack.callback(session.close)
            m=session.env.model;geo=mj,m,mj.MjData(m),old.surface.geometry_pairs(session.env)
        for i,cpu in enumerate(smt.CPUS):
            item=read(OUT/'measure'/f'slot{i}/START.json')
            assert item['cpu']==cpu and fixed.base.service.startticks(item['pid'])!=item['ticks']
        result={};frames=0;total=decisions=0
        assert len(rows)==len(spec)==1024
        for j in (reversed(range(len(rows))) if cold else range(len(rows))):
            guard()
            r=rows[j];job=spec[j];key,arm,cfg=job;c=d['cards'][key]
            ep=OUT/'measure'/f'slot{analysis.LOC[j][0]}'/str(analysis.LOC[j][1])
            n,actor,z,a=check(L,'measure',j,r,job,proof,d)
            assert legacy.independently(c,a)==r['exposure'] and actor.sha==d['policy']
            if cold:
                h,_=tracks(c);p.layout(m,h)
                assert [float(m.geom(nm).size[0]) for nm in p.NAMES[:3]]==c['radii']
            frames+=sensor.validate(ep,r,a,geo,c,tracks,p,guard)
            assert n>START and r['outcome'] in ('timeout','collision') and set(r['contacts'])<=set(p.NAMES[:2])
            assert hashlib.sha256(z['states'][0].tobytes()).hexdigest()==proof[key]['packet']
            assert np.array_equal(z['actions'][0],proof[key]['action'])
            assert all(np.array_equal(cmd,[-1 if t>=4 and c['parked'] else 1,0]) for t,cmd in enumerate(z['actions'][:10]))
            assert all(np.array_equal(cmd,ACTIONS[arm]) for cmd in z['actions'][10:19])
            assert np.array_equal(z['actions'][19:],np.tanh(actor.q.draws).astype('f4')[19:])
            with np.load(ep/'branch.npz',allow_pickle=False) as f:fork=dict(f)
            assert np.array_equal(fork['hidden'],actor.hidden)
            assert np.isfinite(fork['integration']).all() and fork['integration'].shape==z['initial'].shape
            g=np.load(ep/'geometry.npy',allow_pickle=False,mmap_mode='r')
            assert g[:,22].min()>.15
            hsh=hashlib.sha256()
            for buf in (z['initial'],z['states'][:11],z['actions'][:10],z['ids'][:11],a[:START],g[:START+1],fork['integration'],fork['hidden']):
                hsh.update(buf.tobytes())
            stopped_at=float(np.linalg.norm(a[START-1,:2]-a[START-501,:2]))<.025
            assert stopped_at==c['parked']
            root=result.setdefault(key,dict(prefix=hsh.hexdigest(),layout=c['layout'],side=c['side'],parked=stopped_at,
                seen_at=[bool((z['ids'][10]==k).any()) for k in (0,1)],arms={}))
            assert root['prefix']==hsh.hexdigest() and arm not in root['arms']
            def digest(*arrays):
                x=hashlib.sha256()
                for v in arrays:x.update(v.tobytes())
                return x.hexdigest()
            last=z['states'][10]
            signatures=dict(last=digest(last[:57],last[117:119]),earlier=digest(z['states'][:10,:48]),
              body=digest(fork['integration'],z['poses'][:11],z['actions'][:10],a[:START,:7],g[:START+1,:20]),
              anchors=digest(a[START-1,7:]),other=digest(z['states'][:11,48:57],z['states'][:11,117:119]),
              memory=digest(fork['hidden']))
            assert root.setdefault('signatures',signatures)==signatures
            gaps=[float(min(g[START:,k])) for k in (20,21)] if cold else g[START:,20:22].min(0).tolist()
            hit=[p.NAMES.index(name) for name in r['contacts']]
            for k in hit:gaps[k]=0.
            clear=bool(not hit and min(gaps)>=.05)
            if cold:
                assert clear==(n==CAP and not hit and all(float(v)>=.05 for pair in g[START:,20:22] for v in pair))
                islow=math.dist(a[-1,:2],a[-501,:2])<.025
                assert bool(hit and islow)==r['stopped_hit']
            endpoint=min(START+HOLD,n)-1
            dx=a[endpoint,:3]-a[START-1,:3]
            root['arms'][arm]=dict(gap=gaps,clear=clear,hit=hit,stopped=r['stopped_hit'],steps=n,
                  forced_min=float(g[START:min(n,START+HOLD)+1,20:22].min()),
                  continuation_min=float(g[START+HOLD+1:,20:22].min()) if n>START+HOLD else None,
                  decisions=len(z['actions']),outcome=r['outcome'],hold_completed=bool(n>=START+HOLD),
                  continued=bool(n>START+HOLD),delta=dx.tolist(),pre_gap=float(g[:START+1,20:22].min()))
            total+=n;decisions+=len(z['actions'])
        assert len(result)==256 and all(set(r['arms'])==set(ACTIONS) for r in result.values())
        return dict(roots=result,physics=total,decisions=decisions),frames

def run(role):
    cal.resource()
    if role in ('dry','prepare'):return register(role=='dry')
    d=read(AUTH);leases.verify_inputs(d);guard()
    assert d['slots']==analysis.BINS and d['cards']==cards() and d['roles']==ROLES and d['actions']==ACTIONS
    if role!='zero':end(ROLES[ROLES.index(role)-1])
    if role=='close':
        a=end('audit');b=end('review');assert b==end('predict')
        assert a['state']=='AUDIT_PASS' and a['score_sha']==fixed.sha(OUT/'score/RESULT.json')
        files=[HERE,PROTO,CHAIN,AUTH,SOURCES,base.DOC/'T969_SCALE_NOTE.md',Path(analysis.__file__),Path(prior_fit.__file__),Path(net.__file__),*sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in files)<d['bytes_max']-2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json')
        print('READBACK',len(files),a['physics'],b['gate'],flush=True);return
    work=OUT/role
    def execute():
        if role in ('zero','verify'):return native(work,d,role)
        if role=='measure':
            slots=smt.supervise(work,d,role,HERE)
            return [slots[analysis.LOC[j][0]][str(analysis.LOC[j][1])] for j in range(1024)]
        if role in ('predict','review'):return analysis.evaluate(OUT,d,end('score'),role=='review',guard)
        data,n=collect(work,d,role=='audit')
        check=analysis.describe(data,d,role=='audit')
        result=dict(data=data,analysis=check,measure_sha=fixed.sha(OUT/'measure/RESULT.json'))
        if role=='score':return result
        assert role=='audit' and end('score')==result and n>0
        assert sum(r['steps'] for r in check['arms'].values())==data['physics']<=d['maximum']
        assert all(v['contacts']+v['completed']==256 for v in check['arms'].values())
        return dict(state='AUDIT_PASS',actor_updates=0,predictor_updates=0,missing=0,physics=data['physics'],
               decisions=data['decisions'],geometry_rechecked=n,score_sha=fixed.sha(OUT/'score/RESULT.json'),
               arms=check['arms'],groups=check['groups'],quality=check['quality'])
    result=l.record(work,execute);print(role,'PASS',len(result),flush=True)

if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':
        smt.worker(sys.argv[2],int(sys.argv[3]),native)
    else:
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            role=sys.argv[1]
            try:run(role)
            except BaseException:
                if OUT.exists() and not (OUT/('FAILURE_'+role+'.json')).exists():
                    write(OUT/('FAILURE_'+role+'.json'),dict(error=traceback.format_exc()))
                raise

