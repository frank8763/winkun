"""T966. Fixed training-only action interventions. One externally scheduled run."""
import sys,time,os,fcntl,hashlib,math,random,collections
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
import t952_trial as ref
from t952_trial import base,cal,end,fixed,guard,l,leases,legacy,old,oldrun,p,pilot,read,sensor,smt,t,w,write
import t965_policy as net
HERE=Path(__file__).resolve()
CHAIN=HERE.with_name('t966_chain.sh')
PROTO=base.DOC/'T966_CONTROL_PROTOCOL.md'
SOURCES=base.DOC/'T966_CONTROL_SOURCES.md'
AUTH=base.DOC/'T966_CONTROL_AUTHORIZATION.json'
PRIOR=base.DOC/'T965_POLICY_AUTHORIZATION.json'
OUT=fixed.RUNS/'t966_control'
ROLES=['zero','verify','measure','score','audit','close']
ACTIONS={'brake_minus':[-1.,-1.],'brake_plus':[-1.,1.],'drive_minus':[1.,-1.],'drive_plus':[1.,1.]}
GROUPS=['yield','pass','stopped','resume']
CAP=3200
START=1000
HOLD=900
for mod in (pilot,w,legacy,oldrun):
    mod.OUT=OUT;mod.AUTH=AUTH
p.CAP=CAP
def tracks(c):
    with patch.object(p,'CAP',22000):return ref.tracks(c)
w.tracks=legacy.tracks=tracks

def cards():
    # Distances in the generator are nominal, never measured results.
    u=random.Random(2026121506).uniform;items={}
    for i in range(64):
        kind=GROUPS[i%4];sgn=(-1)**(i//4)
        parked=kind in ('stopped','resume')
        x,y=u(-4.12,-2.81),u(-1.91,1.87)
        dx=.08 if parked else .20
        rf,rb=u(.21,.24),u(.21,.24)
        vf,vb=u(.255,.296),u(.232,.282)
        if kind=='yield':
            xf=.43+rf+u(.11,.205);xb=-(.43+rb+u(.09,.17))
            tf,tb=u(3.52,3.92),u(4.55,5.15)
        elif kind=='pass':
            xf=.43+rf+u(.395,.505);xb=-(.43+rb-u(.025,.110))
            tf,tb=u(4.12,4.67),u(4.45,4.95)
        elif kind=='stopped':
            xf=.43+rf+u(.385,.510);xb=-(.43+rb-u(.037,.112))
            tf,tb=u(4.14,4.75),u(4.38,4.94)
        else:
            xf=.43+rf+u(.095,.185);xb=-(.43+rb-u(.07,.167))
            tf,tb=u(1.10,1.42),u(5.34,5.88)
        org=[[x+dx+xf,y+sgn*tf*vf],[x+dx+xb,y-sgn*tb*vb],[x+u(2.52,2.69),y-sgn*u(.69,.94)]]
        paths=[[[7.,0.,-sgn*vf]],[[7.,0.,sgn*vb]],[[7.,.015,-sgn*.035]]]
        items[f'F{i:02d}']=dict(pose=[x,y,0.],goal=[x+u(1.67,1.99),y+u(-.15,.15)],org=org,paths=paths,
           radii=[rf,rb,.218],layout=kind,side=sgn,parked=parked,limit=CAP)
    return items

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

def native(work,d,role,i=None):
    with patch.object(p,'episode',measured):return legacy.native(work,d,role,i)

def kinematics():
    src=fixed.RUNS/'t963_risk/train'
    gap=[];yaw=[]
    for i in range(64):
        group=[]
        for a in range(4):
            ep=src/f'slot{i%16}'/str(i//16+4*a);r=read(ep/'DONE.json')
            assert (r['key'],r['arm'])==(f'F{i:02d}',list(ACTIONS)[a])
            assert r['hashes']['trace.npz']==fixed.sha(ep/'trace.npz')
            with np.load(ep/'trace.npz',allow_pickle=False) as z:group.append(z['poses'])
        gap.append(np.mean([p[7,0]-p[6,0] for p in group[2:]])-np.mean([p[7,0]-p[6,0] for p in group[:2]]))
        yaw.append(abs(group[3][7,2]-group[2][7,2]))
    empty=[]
    for f in sorted((fixed.RUNS/'t957_return/measure').glob('slot*/*/DONE.json')):
        r=read(f)
        if r['arm']!='lock':continue
        assert r['hashes']['trace.npz']==fixed.sha(f.with_name('trace.npz'))
        with np.load(f.with_name('trace.npz'),allow_pickle=False) as z:
            poses=z['poses'];assert np.all(abs(z['actions'][:9])==1)
            empty.append([np.linalg.norm(poses[9,:2]-poses[0,:2]),abs(poses[9,2]-poses[0,2])])
    assert len(empty)==16
    return dict(one_step_m=float(np.median(gap)),one_step_yaw_rad=float(np.median(yaw)),
                sustained_m=float(np.median(empty,0)[0]),sustained_yaw_rad=float(np.median(empty,0)[1]))

def register(dry):
    assert not OUT.exists() and not AUTH.exists()
    assert fixed.sha(PRIOR)=='91542bd810fa539cc0fb8fe44d795b6169a339950e367a784b211ae25d839330'
    prior=read(PRIOR);leases.verify_inputs(prior);previous=fixed.RUNS/'t965_policy'
    assert read(previous/'audit_recovered/RESULT.json')['state']=='AUDIT_PASS'
    inputs=[]
    for name in ('t957_return','t963_risk','t965_policy','t965_paper'):
        root=fixed.RUNS/name;f=root/'LOCAL_READBACK.json'
        t.check_receipt(f);inputs.append(f)
        for a in root.rglob('START.json'):
            s=read(a);assert fixed.base.service.startticks(s['pid'])!=s['ticks']
    assert fixed.base.service.startticks(867766)!='35686148'
    fresh=cards();assert len({tuple(c['pose']) for c in fresh.values()})==len(fresh)==64
    for c in fresh.values():tracks(c)
    extra=[base.DOC/('T'+n+'_AUTHORIZATION.json') for n in
        ['916_YIELD','917_RISK','920_PAIR','921_DELAY','923_WINDOW','924_JOINT','927_TRIO',
        '928_TRIAL','931_REFRESH','934_TRIAL','938_SPEEDCHECK','939_ESCAPE','942_DUAL','945_CLEAR',
        '948_LEAD','949_TRANSFER','951_CROSS','952_TRIAL','955_TRIAL','956_JOINT','957_RETURN','958_SPEED',
        '959_PAIRED','962_SWEEP','963_RISK','965_POLICY']]
    d=l.y.provenance(fresh,extra);d['inputs'].update(prior['inputs'])
    for f in [*inputs,HERE,PROTO,SOURCES,CHAIN,PRIOR,Path(net.__file__),Path(ref.__file__),
            base.DOC/'STAGE_METHOD_REVIEW_20261215.md',base.DOC/'T965_POLICY_RESULTS.md']:
        d['inputs'][base.pin(f)]=fixed.sha(f)
    d.update(policy=prior['preflight']['policy'],roles=ROLES,actions=ACTIONS,resource=cal.resource(),
        kinematics=kinematics(),cpus=smt.topology(),maximum=256*CAP,cap=CAP,start=START,hold=HOLD,
        actor_updates=0,predictor_updates=0,bytes_max=2**30,seed=2026121506)
    assert len(jobs(d,'measure'))==256
    leases.verify_inputs(d)
    print('READY',len(d['inputs']),d['min_gap'],d['kinematics'],d['resource'],flush=True)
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
        assert len(rows)==len(spec)==256
        for j in (reversed(range(len(rows))) if cold else range(len(rows))):
            guard()
            r=rows[j];job=spec[j];key,arm,cfg=job;c=d['cards'][key]
            ep=OUT/'measure'/f'slot{j%16}'/str(j//16)
            n,actor,z,a=legacy.check(L,'measure',j,r,job,proof,d)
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
                  decisions=len(z['actions']),outcome=r['outcome'],hold_completed=bool(n>=START+HOLD),
                  continued=bool(n>START+HOLD),delta=dx.tolist(),pre_gap=float(g[:START+1,20:22].min()))
            total+=n;decisions+=len(z['actions'])
        assert len(result)==64 and all(set(r['arms'])==set(ACTIONS) for r in result.values())
        return dict(roots=result,physics=total,decisions=decisions),frames

def metrics(data,independent=False):
    labels={};rows=data['roots'];by={};sums={}
    for key in sorted(rows):
        r=rows[key];arms=r['arms'];b0,b1,d0,d1=[arms[a] for a in ACTIONS]
        vec=[a['clear'] for a in (b0,b1,d0,d1)]
        if independent:
            br=sum(vec[:2]);dr=sum(vec[2:])
            gain=dr>0 and br==0;slow=br>0 and dr==0
            switch=0<dr+br<4;steer=(br==1 or dr==1)
            paired=any(b['stopped'] and 1 in b['hit'] and d['clear'] for b,d in [(b0,d0),(b1,d1)])
        else:
            gain=any(vec[2:]) and not any(vec[:2]);slow=any(vec[:2]) and not any(vec[2:])
            switch=min(vec)!=max(vec);steer=vec[0]!=vec[1] or vec[2]!=vec[3]
            paired=any(arms['brake_'+sign]['stopped'] and 1 in arms['brake_'+sign]['hit'] and
                       arms['drive_'+sign]['clear'] for sign in ('minus','plus'))
        labels[key]=dict(cross=switch,drive_only=gain,brake_only=slow,steer=steer,stopped_saved=paired,
            parked_saved=paired and r['parked'],all_clear=all(vec),none_clear=not any(vec),
            front_seen=r['seen_at'][0],rear_seen=r['seen_at'][1],pattern=''.join(str(int(v)) for v in vec))
    for group in [*GROUPS,'all']:
        keys=[k for k in sorted(rows) if group=='all' or rows[k]['layout']==group]
        assert len(keys)==(64 if group=='all' else 16)
        by[group]={k:sum(labels[name][k] for name in keys) for k in labels[keys[0]] if k!='pattern'}
    for arm in ACTIONS:
        a=[rows[k]['arms'][arm] for k in sorted(rows)]
        sums[arm]=dict(clear=sum(r['clear'] for r in a),contacts=sum(bool(r['hit']) for r in a),
            front=sum(0 in r['hit'] for r in a),rear=sum(1 in r['hit'] for r in a),stopped=sum(r['stopped'] for r in a),
            completed=sum(r['outcome']=='timeout' for r in a),continued=sum(r['continued'] for r in a),
            steps=sum(r['steps'] for r in a))
    s=by['all'];assert s['cross']+s['all_clear']+s['none_clear']==64
    gate=dict(cross=s['cross']>=16,drive=s['drive_only']>=6,brake=s['brake_only']>=6,parked=s['parked_saved']>=1)
    return dict(groups=by,arms=sums,labels=labels,gate=gate,passed=all(gate.values()))

def run(role):
    cal.resource()
    if role in ('dry','prepare'):return register(role=='dry')
    d=read(AUTH);leases.verify_inputs(d);guard()
    assert d['cards']==cards() and d['roles']==ROLES and d['actions']==ACTIONS
    if role!='zero':end(ROLES[ROLES.index(role)-1])
    if role=='close':
        a=end('audit')
        assert a['state']=='AUDIT_PASS' and a['score_sha']==fixed.sha(OUT/'score/RESULT.json')
        files=[HERE,PROTO,CHAIN,AUTH,SOURCES,Path(net.__file__),*sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in files)<d['bytes_max']-2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json')
        print('READBACK',len(files),a['physics'],a['gate'],flush=True);return
    work=OUT/role
    def execute():
        if role in ('zero','verify'):return native(work,d,role)
        if role=='measure':
            slots=smt.supervise(work,d,role,HERE)
            return [slots[j%16][str(j//16)] for j in range(256)]
        data,n=collect(work,d,role=='audit')
        check=metrics(data,role=='audit')
        result=dict(data=data,analysis=check,measure_sha=fixed.sha(OUT/'measure/RESULT.json'))
        if role=='score':return result
        assert role=='audit' and end('score')==result and n>0
        assert sum(r['steps'] for r in check['arms'].values())==data['physics']<=d['maximum']
        assert all(v['contacts']+v['completed']==64 for v in check['arms'].values())
        return dict(state='AUDIT_PASS',actor_updates=0,predictor_updates=0,missing=0,physics=data['physics'],
               decisions=data['decisions'],geometry_rechecked=n,score_sha=fixed.sha(OUT/'score/RESULT.json'),
               arms=check['arms'],groups=check['groups'],gate=check['gate'],passed=check['passed'])
    result=l.record(work,execute);print(role,'PASS',len(result),flush=True)

if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':
        smt.worker(sys.argv[2],int(sys.argv[3]),native)
    else:
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(sys.argv[1])

