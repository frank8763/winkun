"""T955 matched Stage-only mean interventions. All native work is exclusive and bounded."""
import fcntl, sys, time, math, os, hashlib
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
import t952_trial as prev
import t955_policy as policy
import t955_checks as tests
from t952_trial import l,p,base,fixed,pilot,smt,guard,end,read,write,leases,t,cal
import t919_crowd as crowd
HERE=Path(__file__).resolve()
DOC=base.DOC
PROTO=DOC/'T955_TRIAL_PROTOCOL.md'
AUTH=pilot.AUTH=DOC/'T955_TRIAL_AUTHORIZATION.json'
OUT=pilot.OUT=fixed.RUNS/'t955_trial'
FIT=prev.OUT/'fit_recovered/RESULT.json'
WALL='real_rect_obs_7'
ROLES=['zero','verify','train','hold','screen','case','audit','close']
LIMIT={'train':720000,'hold':154100,'case':204167}
def cards():
    out={}
    for group,count,limit in [('T',8,15000),('H',4,6700)]:
        short=group=='H'
        for j in range(count):
            side=(-1)**j
            n=j//2
            x=-3.873+.137*j+.064*short
            y=-2.457+.572*j+.219*short
            dist=(1.216+.016*n if short else 2.18+.035*n)
            # Convex corner of a translated original box. Directions mirror in Y.
            yaw=-side*math.radians((17,24,21,27)[n]+(2.5 if short else 0.))
            reach=(.695,.738,.664,.713)[n]+.017*short
            offset=(.158,.208,.256,.296)[n]+.026*short
            a=complex(math.cos(yaw),math.sin(yaw))
            corner=complex(x,y)+a*complex(reach,side*offset)
            goal=complex(x,y)+a*dist
            out[group+'W'+str(j)]=dict(pose=[x,y,yaw],goal=[goal.real,goal.imag],limit=limit,
                corner=[corner.real,corner.imag],side=side,kind='wall')
            x+=.349;y+=.126
            front=(1.016+.044*n if short else 1.801+.071*n)
            rear=(.165+.032*n if short else .186+.059*n)
            tf=(6.54+.26*n if short else 10.11+.17*n)
            tb=(8.38+.24*n if short else 12.13+.31*n)
            dy=1.45 if short else 2.012
            drift=(.012,-.013,.022,-.007)[n]
            out[group+'P'+str(j)]=dict(pose=[x,y,0.],goal=[x+dist+.023,y],limit=limit,kind='crossing',
                org=[[x+front,y+side*dy],[x+rear-drift*tb,y-side*(dy+.055)],[x+2.96,y+side*2.63]],
                paths=[[[tf+6.,0.,-side*dy/tf]],[[tb+6.,drift,side*(dy+.055)/tb]],[[15.,.032,-side*.119]]],
                radii=[.233+.004*n,.233+.004*n,.217])
    return out

def schedule(c):
    tr=[[k,arm] for arm in 'ABC' for k in sorted(c) if k.startswith('T')]
    hold=[[k,arm] for k in sorted(c) if k.startswith('H')
          for arm in (['ref','C'] if k=='HP3' else ['ref','A' if 'W' in k else 'B','C'])]
    return dict(train=tr,hold=hold,case=[['D2','B']])

def register():
    assert not (OUT.exists() or AUTH.exists())
    sources=[prev.AUTH,DOC/'T953_PANEL_AUTHORIZATION.json',DOC/'T954_CROWD_AUTHORIZATION.json']
    saved=[read(f) for f in sources]
    for s in saved:leases.verify_inputs(s)
    assert saved[0]['theta']==saved[1]['theta']==saved[2]['theta']
    assert read(FIT)['gain']==saved[1]['gain']==saved[2]['gain']
    assert fixed.sha(FIT)==read(prev.OUT/'test/FIT_SEAL.json')['control']
    files=[HERE,PROTO,Path(policy.__file__),Path(tests.__file__),FIT,prev.HERE,Path(p.__file__),
           Path(policy.old.__file__),Path(policy.old.tr.__file__),Path(smt.__file__),Path(smt.team.__file__),
           Path(crowd.__file__),HERE.with_name('t955_cold.py'),HERE.with_name('t955_start.sh'),
           DOC/'T955_FAILURE_DIAGNOSIS.md',HERE.with_name('t954_failure_recount.py'),*sources,
           p.OUT/'motion/2.npy',p.OUT/'motion/RESULT.json',p.OUT/'verify/RESULT.json']
    for name in ('t952_trial','t953_panel','t954_crowd'):
        folder=fixed.RUNS/name
        guard();t.check_receipt(folder/'LOCAL_READBACK.json')
        assert read(folder/'audit/RESULT.json')['state']=='AUDIT_PASS'
        files.extend([folder/'LOCAL_READBACK.json',folder/'audit/RESULT.json'])
        for f in folder.rglob('START.json'):
            v=read(f)
            assert fixed.base.service.startticks(v['pid'])!=v['ticks']
    extra=[DOC/('T'+a+'_AUTHORIZATION.json') for a in
        ['916_YIELD','917_RISK','920_PAIR','921_DELAY','923_WINDOW','924_JOINT','927_TRIO','928_TRIAL',
         '931_REFRESH','934_TRIAL','938_SPEEDCHECK','939_ESCAPE','942_DUAL','945_CLEAR','948_LEAD',
         '949_TRANSFER','951_CROSS','952_TRIAL']]
    c=cards()
    d=l.y.provenance(c,extra)
    for source in saved:
        for key,h in source['inputs'].items():
            assert d['inputs'].setdefault(key,h)==h,key
    for f in files:
        assert d['inputs'].setdefault(base.pin(f),fixed.sha(f))==fixed.sha(f)
    assert len({tuple(z['pose'][:2]) for z in c.values()})==len(c)==24
    for z in c.values():
        if z['kind']=='crossing':prev.tracks(z)
    c['D2']=dict(p.end('motion')['cards']['2'],kind='crowd')
    jobs=schedule(c)
    assert [len(jobs[n]) for n in LIMIT]==[48,23,1]
    assert {role:sum(c[k]['limit'] for k,_ in v) for role,v in jobs.items()}==LIMIT
    d.update(theta=saved[0]['theta'],gain=read(FIT)['gain'],cards=c,jobs=jobs,limits=LIMIT,roles=ROLES,
             max_bytes=512*2**20,resource=cal.resource(),cpus=smt.topology(),tests=tests.check(),
             actor_updates=0,optimizer=0,global_panel=False,case_id=2,role_seconds=1800,wait_seconds=1200)
    leases.verify_inputs(d);guard()
    write(AUTH,d);OUT.mkdir()
    print('REGISTERED',len(d['inputs']),fixed.sha(AUTH),d['min_gap'],flush=True)

class Actor(crowd.Actor):
    def __init__(self,L,arm,model,c,cfg):
        self.q=policy.make(L,cfg['theta'],cfg['gain'],arm)
        self.L=L;self.hidden=None;self.ctrl=None;self.sat=[0,0];self.spin=0
        base.set_stream(self.q,None)
    def command(self,k,x,pose,centers):
        return super().command(k,x,None,None)

def motion(c):
    if c['kind']=='crowd':
        with patch.object(p,'CAP',204167):return p.tracks(2)
    if c['kind']=='crossing':
        with patch.object(p,'CAP',c['limit']):return prev.tracks(c)
    h=np.zeros((1,5,5));h[0,:,4]=.24
    h[0,:,:2]=[[34.+3*j,37.] for j in range(5)]
    return h,np.tile(h[:,:,:2],(c['limit']+1,1,1))

def layout(m,c,h):
    p.layout(m,h)
    if c['kind']!='wall':return
    from t761_geometry import refit_world
    g=m.geom(WALL).id
    assert np.array_equal(m.geom_quat[g],[1.,0.,0.,0.])
    m.geom_pos[g,:2]=np.asarray(c['corner'])+m.geom_size[g,:2]*[1.,c['side']]
    adr=int(m.body_bvhadr[0])
    leaf,=[j for j in range(adr,adr+int(m.body_bvhnum[0])) if m.bvh_nodeid[j]==g and (m.bvh_child[j]==-1).all()]
    m.bvh_aabb[leaf,:3]=m.geom_pos[g]
    refit_world(m,[m.geom(n).id for n in p.NAMES])

def native(work,d,role,i=None):
    probe=role in ('zero','verify')
    tasks=[(k,'C') for k in sorted(d['cards'])] if probe else d['jobs'][role][(i or 0)::16]
    result={}
    with ExitStack() as stack:
        L,N=l.bind(stack,work,pilot.CPU)
        fixed.base.frozen_native_setup.install(None)
        import mujoco as mj
        if probe:
            for name in ('mj_step','mj_step1','mj_step2'):stack.enter_context(patch.object(mj,name,base.core.forbid))
        stack.enter_context(patch.object(p,'Actor',Actor))
        guard();N.start(pilot.CPU-8,time.time()+1790);stack.callback(N.close)
        for j,(key,arm) in enumerate(tasks):
            guard();c=d['cards'][key];h,centers=motion(c)
            ep=work/str(j);ep.mkdir()
            write(ep/'ATTEMPT.json',dict(key=key,arm=arm,cap=0 if probe else c['limit']))
            with patch.object(p.sc,'layout',lambda m,z:layout(m,z,h)):
                s,v=p.sc.opened(d,key,N.worker,guard,ep)
            try:
                if key=='D2':assert v==p.end('verify')['4']['reset']
                if not probe:assert v==end('verify')[key]['reset']
                if probe:
                    x=s.packet().copy()
                    seen=p.expose(s,[s.env.model.geom(n).id for n in p.NAMES],mj)
                    assert not s.steps and not s.env._collision() and p.zero.body_bounds(s.env)['inside']
                    if c['kind']=='wall':
                        assert min(x[8:40])*6<.59 and not (seen>=0).any()
                    elif c['kind']=='crossing':assert len(set(seen[seen>=0]))>=2
                    first={a:Actor(L,a,None,None,d).command(0,x,None,None).tolist() for a in ['ref','A','B','C']}
                    assert len({tuple(vv) for vv in first.values()})==1
                    if key=='D2':assert first['B']==p.end('verify')['4']['action']
                    result[key]=dict(reset=v,first=first['C'],seen=len(set(seen.tolist())-{-1}))
                else:
                    with patch.object(p,'CAP',c['limit']):
                        row=p.episode(ep,s,arm,L,None,dict(theta=d['theta'],gain=d['gain']),c,h,centers,False,mj)
                    row['key']=key
                    write(ep/'DONE.json',row);result[str(j)]=row
            finally:s.close()
    if role=='verify':assert result==end('zero')
    return result

def run(role):
    guard();cal.resource()
    if role=='prepare':return register()
    d=read(AUTH);leases.verify_inputs(d)
    assert d['tests']==tests.check() and d['jobs']==schedule(d['cards']) and d['limits']==LIMIT
    assert d['gain']==read(FIT)['gain']
    if role!='zero' and role!='audit':end(ROLES[ROLES.index(role)-1])
    if role=='close':
        a=end('audit')
        assert a['state']=='AUDIT_PASS' and not a['missing']
        for f in OUT.rglob('START.json'):
            rec=read(f)
            assert fixed.base.service.startticks(rec['pid'])!=rec['ticks']
        files=[HERE,AUTH,PROTO,FIT,Path(policy.__file__),Path(tests.__file__),HERE.with_name('t955_cold.py'),
               HERE.with_name('t955_start.sh'),*sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in files)<d['max_bytes']-2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json')
        print('READBACK',len(files),a['passed'],flush=True);return
    work=OUT/role
    def execute():
        if role in ('zero','verify'):return native(work,d,role)
        if role in ('train','hold'):
            slots=smt.supervise(work,d,role,HERE)
            return [slots[j%16][str(j//16)] for j in range(len(d['jobs'][role]))]
        if role=='case':
            assert end('screen')['admit_case']
            return native(work,d,role)
        from t955_cold import review
        assert role in ('screen','audit')
        return review(sys.modules[__name__],work,d,role)
    result=l.record(work,execute)
    print(role,'PASS',result.get('admit_case',len(result)) if isinstance(result,dict) else len(result),flush=True)

if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':
        assert sys.argv[2] in ('train','hold')
        smt.worker(sys.argv[2],int(sys.argv[3]),native)
    else:
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(sys.argv[1])
