"""Paired, obstacle-free return test. No navigation updates, no switching controllers."""
import sys,fcntl,time,math
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import numpy as np
import t956_trial as prev
from t956_trial import (guard,leases,cal,fixed,smt,pilot,l,p,base,crowd,DOC,read,write,t,end,
                        layout,motion,exited,CAP)
from t956_policy import parent as frozen
HERE=Path(__file__).resolve()
OUT=pilot.OUT=fixed.RUNS/'t957_return'
AUTH=pilot.AUTH=DOC/'T957_RETURN_AUTHORIZATION.json'
ROLES=['zero','verify','measure','audit','close']
def cards():
    out={}
    # Mirrored within each draw. Each of the three arms uses the same goal.
    rng=np.random.default_rng(9571215)
    for i,r in enumerate(rng.uniform(.85,1.55,8)):
        for sign in [1,-1]:
            n=2*i+int(sign<0)
            x=-1.941+.1221*n;y=-1.835+.2331*n
            direction=.3*math.sin(i+1)
            goal=[x+r*math.cos(direction),y+r*math.sin(direction)]
            for label,angle in [('A',12),('B',40)]:
                out[f'{label}{n:02}']=dict(kind='empty',family=i,slot=n,sign=sign,bearing=angle,
                    pose=[x,y,direction-sign*math.radians(angle)],goal=goal,radius=float(r),limit=CAP)
    return out
def jobs():
    return [[f'{k}{i:02}',a] for k,a in [('A','small'),('B','large'),('B','lock')] for i in range(16)]
def files():
    return [HERE,HERE.with_name('t957_cold.py'),HERE.with_name('t957_chain.sh'),DOC/'T957_SOURCES.md',
        DOC/'T957_RETURN_PROTOCOL.md',DOC/'T956_JOINT_RESULTS.md',DOC/'T910_DIRECT_RESULTS.md',
        prev.AUTH,prev.HERE,prev.OUT/'LOCAL_READBACK.json',prev.OUT/'audit_recovery/RESULT.json',
        fixed.RUNS/'t956_report/LOCAL_READBACK.json',Path(frozen.__file__),prev.old.HERE,
        Path(smt.__file__),Path(smt.team.__file__),Path(p.__file__),Path(p.sc.__file__),Path(l.__file__),
        Path(crowd.__file__),Path(prev.policy.__file__),Path(prev.old.policy.__file__),Path(cal.__file__)]
def register():
    assert not AUTH.exists() and not OUT.exists() and exited(prev.OUT,prev.AUTH)==39
    t.check_receipt(prev.OUT/'LOCAL_READBACK.json');t.check_receipt(fixed.RUNS/'t956_report/LOCAL_READBACK.json')
    a=read(prev.OUT/'audit_recovery/RESULT.json')
    assert a['state']=='AUDIT_PASS' and not a['eligible'] and not a['actor_updates']
    old=read(prev.AUTH);leases.verify_inputs(old)
    c=cards()
    assert len(set(tuple(v['pose']) for v in c.values()))==32
    assert len(set(tuple(w) for v in c.values() for w in [v['pose'][:2],v['goal']]))==32
    d=l.y.provenance(c,[DOC/f'T{n}_AUTHORIZATION.json' for n in prev.EXTRA]+[prev.AUTH])
    for k,h in old['inputs'].items():assert d['inputs'].setdefault(k,h)==h,k
    for f in files():assert d['inputs'].setdefault(base.pin(f),fixed.sha(f))==fixed.sha(f)
    d.update(jobs=jobs(),theta=old['theta'],gain=old['gain'],roles=ROLES,maximum=48*CAP,
             max_bytes=192*2**20,role_seconds=1800,wait_limit=1200,cpus=smt.topology(),
             resource=cal.resource(),global_panel=False,crowd_case=False,actor_updates=0,optimizer=0)
    assert d['resource']['physical_free']==list(range(8,16))
    leases.verify_inputs(d);guard();write(AUTH,d);OUT.mkdir()
    print('REGISTERED',fixed.sha(AUTH),len(d['inputs']),d['points_checked'],d['min_gap'],flush=True)

class Actor(crowd.Actor):
    def __init__(self,L,arm,model,c,cfg):
        self.L=L;self.hidden=None;self.ctrl=None;self.sat=[0,0];self.spin=0
        self.constant=None
        if arm=='lock':
            self.constant=np.array([1.,c['sign']],dtype='f4')
        else:
            assert arm in ('small','large')
            self.q=frozen.make(L,cfg['theta'],cfg['gain'])
            base.set_stream(self.q,None)
    def command(self,k,x,pose,centers):
        if self.constant is not None:return self.constant.copy()
        return super().command(k,x,None,None)

def check_reset(s,v,c,L,d,mj):
    x=s.packet().copy()
    assert not s.steps and not s.env._collision() and p.zero.body_bounds(s.env)['inside']
    assert not (p.expose(s,[s.env.model.geom(n).id for n in p.NAMES],mj)>=0).any()
    assert len(x)==120 and np.all(x[:48]==1.)
    angle=math.radians(c['sign']*c['bearing'])
    np.testing.assert_allclose(10*x[51:53],np.array([math.cos(angle),math.sin(angle)])*c['radius'],rtol=0,atol=5e-7)
    u=Actor(L,'small' if c['bearing']==12 else 'large',None,c,d).command(0,x,None,None)
    q=prev.old.Actor(L,'ref',None,None,d)
    assert np.array_equal(u,q.command(0,x,None,None))
    assert np.array_equal(Actor(L,'lock',None,c,d).command(0,None,None,None),[1,c['sign']])
    return dict(reset=v,first=u.tolist(),local_goal=(10*x[51:53]).tolist())

def native(work,d,role,i=None):
    check=role in ('zero','verify')
    tasks=[(k,'reset') for k in sorted(d['cards'],reverse=role=='verify')] if check else d['jobs'][i::16]
    proof=None if check else end('verify')
    result={}
    with ExitStack() as stack:
        L,N=l.bind(stack,work,pilot.CPU)
        fixed.base.frozen_native_setup.install(None)
        import mujoco as mj
        if check:
            for f in ('mj_step','mj_step1','mj_step2'):stack.enter_context(patch.object(mj,f,base.core.forbid))
        stack.enter_context(patch.object(p,'Actor',Actor))
        guard();N.start(pilot.CPU-8,time.time()+1790);stack.callback(N.close)
        for j,(key,arm) in enumerate(tasks):
            guard();c=d['cards'][key];h,centers=motion(c)
            ep=work/str(j);ep.mkdir()
            write(ep/'ATTEMPT.json',dict(key=key,arm=arm,cap=0 if check else CAP))
            with patch.object(p.sc,'layout',lambda m,z:layout(m,z,h)):
                s,v=p.sc.opened(d,key,N.worker,guard,ep)
            try:
                if check:result[key]=check_reset(s,v,c,L,d,mj)
                else:
                    assert v==proof[key]['reset'] and i==c['slot']
                    with patch.object(p,'CAP',CAP):
                        row=p.episode(ep,s,arm,L,None,d,c,h,centers,False,mj)
                    row['key']=key
                    write(ep/'DONE.json',row);result[str(j)]=row
            finally:s.close()
    if role=='verify':assert result==end('zero')
    return result

def run(role):
    guard();cal.resource()
    if role=='prepare':return register()
    d=read(AUTH);leases.verify_inputs(d)
    assert d['cards']==cards() and d['jobs']==jobs() and smt.topology()==d['cpus']
    assert sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())<d['max_bytes']-2**20
    if role!='zero':end(ROLES[ROLES.index(role)-1])
    if role=='close':
        a=end('audit')
        assert a['state']=='AUDIT_PASS' and not a['missing'] and exited(OUT,AUTH)==20
        bundle=list(dict.fromkeys([AUTH,*files(),*sorted(f for f in OUT.rglob('*') if f.is_file())]))
        assert sum(f.stat().st_size for f in bundle)<d['max_bytes']-2**20
        t.receipt(bundle,OUT/'LOCAL_READBACK.json');t.check_receipt(OUT/'LOCAL_READBACK.json')
        print('READBACK',len(bundle),a['groups'],flush=True);return
    work=OUT/role
    def execute():
        if role in ('zero','verify'):return native(work,d,role)
        if role=='measure':
            slots=smt.supervise(work,d,role,HERE)
            return [slots[j%16][str(j//16)] for j in range(len(d['jobs']))]
        assert role=='audit'
        import t957_cold
        return t957_cold.audit(sys.modules[__name__],work,d)
    result=l.record(work,execute)
    print(role,'PASS',len(result),flush=True)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':
        assert sys.argv[2]=='measure'
        smt.worker('measure',int(sys.argv[3]),native)
    else:
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(sys.argv[1])
