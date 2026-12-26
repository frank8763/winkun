"""Matched episodic cost ablation with instrumented physical clearances."""
from contextlib import ExitStack
from unittest.mock import patch
from pathlib import Path
import fcntl
import sys
import time
import numpy as np
import t942_dual_trial as legacy
import t942_dual as policy
import t945_surface as surface
from t942_dual_trial import pilot, w, oldrun, p, l, t, fixed, base, smt, leases, read, write, end, guard, tracks

HERE=Path(__file__).resolve()
OUT=fixed.RUNS/'t945_clear'
AUTH=base.DOC/'T945_CLEAR_AUTHORIZATION.json'
PROTO=base.DOC/'T945_CLEAR_PROTOCOL.md'
SOURCE=base.DOC/'T942_DUAL_AUTHORIZATION.json'
LAST=fixed.RUNS/'t942_dual_trial'
ROLES=['prepare','zero','verify','train','fit','test','audit','close']
for mod in [pilot,w,oldrun,legacy]:
    mod.OUT=OUT
    mod.AUTH=AUTH
PROBES=[[-1.,0.],[-.12,0.],[.13,0.],[1.,0.],[.13,-.45],[.13,.45]]
ARMS=['T934','T942','return','safe']

def cards():
    result={}
    for group,(x0,y0,delay) in enumerate([(-3.416,-1.31,.00),(-2.703,2.164,.50),
                                         (-2.823,-2.452,.19),(-3.211,.758,.37)]):
        for i,side in enumerate([1.,-1.]):
            for j,kind in enumerate(('early','late','slantE','slantL')):
                x=x0-.117*i-.032*j
                y=y0+.205*i+.043*j
                early=j%2==0
                tf=(9.6 if early else 13.0)+delay+.12*j
                tb=(11.6 if early else 10.0)+delay
                xf=(1.92 if early else 2.08)+delay*.10
                xb=(.10 if early else -.04)+delay*.045
                vf,vb=((-0.028,0.023) if j>=2 else (0.,0.))
                yf=1.91+.09*delay
                yr=2.03+.08*delay
                org=[[x+xf-vf*tf,y+side*yf],[x+xb-vb*tb,y-side*yr],[x+3.13,y-side*1.36]]
                paths=[[[tf+9,vf,-side*yf/tf]],[[tb+9,vb,side*yr/tb]],[[15.,.029,-side*.11]]]
                result[f'{group}{i}{kind}']=dict(pose=[x,y,0.],goal=[x+2.72+.03*group,y],
                    limit=p.CAP,org=org,paths=paths,radii=[.26,.238,.219])
    return result

def register():
    assert not OUT.exists() and not AUTH.exists()
    t.check_receipt(LAST/'LOCAL_READBACK_FINAL.json')
    prior=read(SOURCE);leases.verify_inputs(prior)
    new=cards()
    design=l.y.provenance(new,[SOURCE,base.DOC/'T939_ESCAPE_AUTHORIZATION.json'])
    old=prior['inputs']
    for path in (HERE,PROTO,Path(surface.__file__),Path(legacy.__file__),Path(policy.__file__),SOURCE,
                 LAST/'fit_recovered/RESULT.json',LAST/'LOCAL_READBACK_FINAL.json'):
        old[base.pin(path)]=fixed.sha(path)
    design['inputs'].update(old)
    for card in new.values():tracks(card)
    design.update(roles=ROLES,maximum=160*p.CAP,theta=prior['theta'],cpus=smt.topology(),
                  arms=ARMS,probes=PROBES,margin=surface.MARGIN,stride=surface.STRIDE)
    leases.verify_inputs(design);guard();write(AUTH,design);OUT.mkdir()

class Actor(legacy.old.Actor):
    def __init__(self,L,arm,model,card,cal):
        if arm=='T917':
            super().__init__(L,arm,model,card,cal);return
        weights=None
        if arm=='T942':weights=read(LAST/'fit_recovered/RESULT.json')['safe']['weights']
        elif arm in ('return','safe'):weights=end('fit')[arm]['weights']
        self.q=policy.make(L,cal['theta'],weights,cal['offset'],True)
        self.L=L;self.hidden=None;self.ctrl=None;self.sat=[0,0];self.spin=0
        base.set_stream(self.q,None)

def jobs(design,role):
    train=role=='train'
    keys=sorted(k for k in design['cards'] if k[0] in ('01' if train else '23'))
    pairs=[('sample',v) for v in PROBES] if train else [(arm,None) for arm in ARMS]
    return [(key,arm,dict(theta=design['theta'],offset=v)) for arm,v in pairs for key in keys]

legacy.Actor=w.Actor=oldrun.Actor=Actor
legacy.jobs=jobs

def native(work,design,role,i=None):
    with patch.object(p,'episode',surface.measured):
        return legacy.native(work,design,role,i)

def verify(role,L,design,geometry=None):
    for idx,(row,actor,z,physical,card) in enumerate(legacy.verify(L,design,role)):
        episode=OUT/role/f'slot{idx%16}'/str(idx//16)
        times,qpos,gaps,pairs=surface.check(episode,row,physical)
        if geometry is not None:
            env,mj,data=geometry
            h,centers=tracks(card)
            geoms=[env.model.geom(name).id for name in p.NAMES]
            assert np.array_equal(env.model.geom_size[geoms,0],h[0,:,4])
            assert np.array_equal(pairs,surface.geometry_pairs(env))
            place=p.fixture(env.model,geoms,centers)
            for sample in {0,len(times)//2,len(times)-1,int(gaps.min(1).argmin())}:
                guard();place(int(times[sample]))
                replay=surface.distances(mj,env.model,data,pairs,qpos[sample])
                np.testing.assert_allclose(replay,gaps[sample],rtol=0.,atol=2e-8)
        stop=bool(row['contacts'] and len(physical)>500 and
                  np.linalg.norm(physical[-1,:2]-physical[-501,:2])<.025)
        assert stop==row['stopped_hit']
        multi=policy.multi(physical)
        assert multi==policy.multi(physical,True)
        yield row,actor,multi

def fit(L,design,geometry=None):
    groups={};details=[];initial={}
    for row,actor,multi in verify('train',L,design,geometry):
        key=row['key'];contexts=[x for x in actor.traces if x is not None]
        if contexts:assert initial.setdefault(key,contexts[0])==contexts[0]
        gap=row['surface']
        cost=(1.5*(row['outcome'] in ('collision','boundary'))+int(row['stopped_hit'])
              +float(np.clip((.12-gap)/.12,0,1.5)))
        reward=float(row['outcome']=='arrival')-.1*row['steps']/p.CAP
        groups.setdefault(key,[]).append((reward,cost,row['cal']['offset'],contexts))
        details.append(dict(key=key,offset=row['cal']['offset'],surface=gap,cost=cost,multi=multi,
                            active=len(contexts),outcome=row['outcome'],stop_hit=row['stopped_hit']))
    assert len(groups)==16 and len(details)==96 and all(len(v)==6 for v in groups.values())
    assert initial, 'No active lidar contexts to train on'
    return dict(**policy.fit(L.torch,groups,guard),training=details)

def verdict(items):
    counts={}
    for arm,rows in items.items():
        g=list(rows.values());assert len(g)==16
        counts[arm]=dict(**{name:sum(v['outcome']==name for v in g) for name in ('arrival','collision','timeout','boundary')},
            margin_arrival=sum(v['margin_arrival'] for v in g),stop_hit=sum(v['stop_hit'] for v in g),
            multi=sum(v['multi']>=100 for v in g),mean_gap=sum(v['gap'] for v in g)/16,
            min_gap=min(v['gap'] for v in g),mean_time=sum(v['seconds'] for v in g)/16)
    safe=counts['safe']
    ok=(safe['margin_arrival']>counts['return']['margin_arrival'] and
        safe['margin_arrival']>=counts['T942']['margin_arrival'] and safe['multi']>=8 and
        not safe['stop_hit']+safe['timeout']+safe['boundary'])
    for arm in ('T942','return'):
        compare=counts[arm]
        ok=ok and safe['collision']<=compare['collision'] and safe['mean_gap']>=compare['mean_gap'] and safe['min_gap']>=compare['min_gap']
        ok=ok and all(v['outcome']!='arrival' or items['safe'][k]['outcome']=='arrival' for k,v in items[arm].items())
    return counts,bool(ok)

def inspect(work,design,role):
    with ExitStack() as stack:
        L,N=l.bind(stack,work,14);sys.argv[1]='audit'
        if role=='fit':return fit(L,design)
        fixed.base.frozen_native_setup.install(None)
        import mujoco as mj
        for method in ['mj_step','mj_step1','mj_step2']:stack.enter_context(patch.object(mj,method,base.core.forbid))
        guard();N.start(6,time.time()+1790);stack.callback(N.close)
        key=sorted(design['cards'])[0];h,_=tracks(design['cards'][key])
        with patch.object(p.sc,'layout',lambda model,card:p.layout(model,h)):
            session,_=p.sc.opened(design,key,N.worker,guard,work)
        stack.callback(session.close)
        geometry=session.env,mj,mj.MjData(session.env.model)
        assert fit(L,design,geometry)==end('fit')
        items={arm:{} for arm in ARMS}
        for row,actor,multi in verify('test',L,design,geometry):
            gap=row['surface']
            items[row['arm']][row['key']]=dict(outcome=row['outcome'],gap=gap,
                margin_arrival=row['outcome']=='arrival' and gap>=surface.MARGIN,
                stop_hit=row['stopped_hit'],seconds=row['seconds'],stopped_s=row['stopped_s'],multi=multi,
                active=sum(x is not None for x in actor.traces),contacts=row['contacts'])
        counts,eligible=verdict(items)
        total=sum(x['steps'] for k in ['train','test'] for x in end(k))
        assert total<=design['maximum'] and len(end('test'))==64
        return dict(state='AUDIT_PASS',counts=counts,eligible=eligible,items=items,physics=total,missing=0)

def run(role):
    guard()
    if role=='prepare':return register()
    design=read(AUTH);leases.verify_inputs(design)
    if role!='zero':end(ROLES[ROLES.index(role)-1])
    if role=='close':
        assert sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())<1.5*2**30
        return t.receipt([HERE,AUTH,PROTO,Path(surface.__file__),*sorted(f for f in OUT.rglob('*') if f.is_file())],OUT/'LOCAL_READBACK.json')
    work=OUT/role
    def execute():
        if role in ('zero','verify'):return native(work,design,role)
        if role in ('fit','audit'):return inspect(work,design,role)
        slots=smt.supervise(work,design,role,HERE)
        return [slots[j%16][str(j//16)] for j in range(len(jobs(design,role)))]
    result=l.record(work,execute)
    print(role,'PASS',result.get('eligible',len(result)) if isinstance(result,dict) else len(result),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='worker':smt.worker(sys.argv[2],int(sys.argv[3]),native)
    else:
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(sys.argv[1])
