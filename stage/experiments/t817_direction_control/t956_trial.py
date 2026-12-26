"""T956. One shared antithetic cohort, two fixed updates, disjoint center test."""
import sys, time, fcntl, math, os, json
from contextlib import ExitStack
from unittest.mock import patch
from pathlib import Path
import numpy as np
import t955_trial as old
import t956_policy as policy
import t947_range as distance
from t955_trial import l,p,base,fixed,pilot,smt,guard,end,read,write,leases,t,cal,crowd,layout,motion,DOC,FIT,WALL

HERE=Path(__file__).resolve()
OUT=pilot.OUT=fixed.RUNS/'t956_joint'
AUTH=pilot.AUTH=DOC/'T956_JOINT_AUTHORIZATION.json'
PROTO=DOC/'T956_JOINT_PROTOCOL.md'
ROLES=['zero','verify','train','fit','test','score','audit','close']
CAP=15000
STRIDE=25
ZERO=[0.]*policy.DIM
ARMS=['ref','return','safety']
LIMIT={'train':112*CAP,'test':48*CAP}
EXTRA=['916_YIELD','917_RISK','920_PAIR','921_DELAY','923_WINDOW','924_JOINT','927_TRIO',
       '928_TRIAL','931_REFRESH','934_TRIAL','938_SPEEDCHECK','939_ESCAPE','942_DUAL',
       '945_CLEAR','948_LEAD','949_TRANSFER','951_CROSS','952_TRIAL','955_TRIAL']

def cards():
    out={}
    # Fresh mirror pairs. Same trial timing and goal scale on both splits.
    for split in 'TH':
        held=int(split=='H')
        for i in range(8):
            s=(-1)**i
            n=i//2
            x=-4.173+.219*i+.103*held
            y=-2.913+.683*i+.231*held
            yaw=-s*math.radians((18,22,25,20)[n]+1.3*held)
            reach=(.708,.735,.687,.756)[n]+.008*held
            offset=(.156,.192,.225,.267)[n]+.007*held
            z=complex(x,y);rot=complex(math.cos(yaw),math.sin(yaw))
            corner=z+rot*complex(reach,s*offset)
            goal=z+rot*(2.071+.031*n+.015*held)
            out[split+'W'+str(i)]=dict(kind='wall',side=s,pose=[x,y,yaw],goal=[goal.real,goal.imag],
                corner=[corner.real,corner.imag],limit=CAP)
            x+=.318;y+=.162
            front=(1.094,1.36,1.635,1.87)[n]+.029*held
            rear=(.19,.225,.286,.335)[n]+.013*held
            tf=(6.72,7.91,9.11,10.23)[n]+.18*held
            tb=tf+(2.85,2.61,2.26,2.54)[n]+.11*held
            dy=(1.52,1.71,1.91,2.07)[n]+.019*held
            drift=(.009,-.011,.017,-.016)[n]
            speed=s*(dy+.09)/tb
            mult=(1.,.76,1.27,1.)[n]
            out[split+'P'+str(i)]=dict(kind='crossing',pose=[x,y,0.],goal=[x+2.159+.038*n+.013*held,y],
                org=[[x+front,y+s*dy],[x+rear-drift*tb,y-s*(dy+.09)],[x+3.071,y-s*1.56]],
                paths=[[[tf+6.,0.,-s*dy/tf]],[[.73*tb,drift,speed],[tb+6.,drift,speed*mult]],
                       [[16.,.045,-s*.11]]],radii=[.229+.004*n,.229+.004*n,.219],limit=CAP)
    return out

def schedule(c):
    return {role:[[key,arm] for arm in tags for key in sorted(c) if key.startswith(prefix)]
        for role,prefix,tags in [('train','T',['ref','+0','-0','+1','-1','+2','-2']),('test','H',ARMS)]}

def noise(c):
    rng=np.random.default_rng(9561215)
    return {k:rng.standard_normal((3,policy.DIM)).tolist() for k in sorted(c) if k.startswith('T')}

def weights(d,key,arm,fit=None):
    if arm=='ref':return ZERO
    if key[0]=='H':
        assert arm in ARMS and fit['feasible']
        return fit['weights'][arm]
    return (np.array(d['noise'][key][int(arm[1])])*policy.SIGMA*(1 if arm[0]=='+' else -1)).tolist()

def exited(folder,auth):
    n=0
    for path in folder.rglob('START.json'):
        r=read(path)
        assert r['auth']==fixed.sha(auth) and fixed.base.service.startticks(r['pid'])!=r['ticks']
        cpu=smt.CPUS[int(path.parent.name[4:])] if path.parent.name.startswith('slot') else 14
        assert r['cpu']==cpu
        n+=1
    return n

def files():
    return [HERE,PROTO,Path(policy.__file__),HERE.with_name('t956_audit.py'),HERE.with_name('t956_chain.sh'),
            DOC/'T956_SOURCES.md',DOC/'T955_RECOUNT_20261215.md',DOC/'T955_STATUS_SNAPSHOT.md',
            DOC/'T955_REPORT_READBACK.json',DOC/'T955_REVIEW_AUTHORIZATION.json',old.AUTH,
            old.OUT/'audit/RESULT.json',old.OUT/'LOCAL_READBACK.json',old.HERE,FIT,
            Path(distance.__file__),Path(distance.hull.__file__),Path(cal.__file__),Path(cal.prev.__file__),Path(old.prev.tracks.__globals__['__file__']),
            Path(crowd.__file__),Path(smt.__file__),Path(smt.team.__file__),Path(p.__file__),Path(l.__file__),
            Path(policy.parent.__file__),Path(policy.parent.tr.__file__),Path(t.__file__),Path(leases.__file__)]

def register():
    assert not OUT.exists() and not AUTH.exists()
    assert exited(old.OUT,old.AUTH)==38
    guard();t.check_receipt(old.OUT/'LOCAL_READBACK.json')
    assert read(old.OUT/'audit/RESULT.json')['state']=='AUDIT_PASS'
    for m in read(DOC/'T955_REPORT_READBACK.json')['members']:
        f=DOC/'T955_STATUS_SNAPSHOT.md' if m['path']=='stage/docs/RESEARCH_STATUS.md' else fixed.ROOT/m['path']
        assert fixed.sha(f)==m['sha256']
    parent=read(old.AUTH)
    leases.verify_inputs(parent)
    assert parent['gain']==read(FIT)['gain']
    c=cards()
    points=[tuple(u) for card in c.values() for u in (card['pose'][:2],card['goal'])]
    assert len(set(points))==64
    for card in c.values():motion(card)
    d=l.y.provenance(c,[DOC/f'T{n}_AUTHORIZATION.json' for n in EXTRA])
    for k,h in parent['inputs'].items():assert d['inputs'].setdefault(k,h)==h
    for f in files():assert d['inputs'].setdefault(base.pin(f),fixed.sha(f))==fixed.sha(f)
    jobs=schedule(c)
    assert {role:sum(c[k]['limit'] for k,_ in j) for role,j in jobs.items()}==LIMIT
    d.update(jobs=jobs,noise=noise(c),theta=parent['theta'],gain=parent['gain'],roles=ROLES,limits=LIMIT,
             maximum=sum(LIMIT.values()),max_bytes=512*2**20,role_seconds=1800,wait_limit=1200,
             resource=cal.resource(),cpus=smt.topology(),checks=policy.tests(),sigma=policy.SIGMA,
             geometry_stride=STRIDE,actor_updates_max=2,optimizer=0,global_panel=False,crowd_case=False)
    assert d['resource']['physical_free']==list(range(8,16))
    leases.verify_inputs(d);guard()
    write(AUTH,d);OUT.mkdir()
    print('REGISTERED',fixed.sha(AUTH),d['points_checked'],d['min_gap'],flush=True)

class Actor(crowd.Actor):
    def __init__(self,L,arm,model,card,cfg):
        self.q=policy.make(L,cfg['theta'],cfg['gain'],cfg['w'])
        self.L=L;self.hidden=None;self.ctrl=None;self.sat=[0,0];self.spin=0
        base.set_stream(self.q,None)
    def command(self,k,x,pose,centers):
        return super().command(k,x,None,None)

def pairs(m,c):
    names=[WALL] if c['kind']=='wall' else p.NAMES[:3]
    return [(i,m.geom(name).id) for i in cal.prev.bodies(m) for name in names]

def snapshot(mj,m,data,ids,qpos,cold):
    data.qpos[:]=qpos
    mj.mj_forward(m,data)
    hit=cal.prev.contacts(data)
    vals=[]
    for i,j in ids:
        raw=mj.mj_geomDistance(m,data,i,j,1.,None)
        if raw<=0 or (m.geom_type[i]==6 and m.geom_type[j]==5 and
                      math.hypot(data.geom_xmat[i,2],data.geom_xmat[i,5])<=1.000001e-10):
            raw=distance.repair(m,data,i,j,raw,(i,j) in hit,cold)[0]
        vals.append(raw)
    idx=int(np.argmin(vals))
    return [float(vals[idx]),*ids[idx]]

def measured(ep,s,arm,L,cfg,c,h,centers,mj):
    m=s.env.model
    data=mj.MjData(m)
    ids=pairs(m,c)
    rows=[]
    def save(k):
        z=s.env.data.qpos.copy()
        rows.append([k,*z,*snapshot(mj,m,data,ids,z,False)])
    step=s.native.step_checked
    def after(e,u):
        res=step(e,u);k=s.steps+1
        if not k%STRIDE:save(k)
        return res
    save(0)
    with patch.object(s.native,'step_checked',after),patch.object(p,'CAP',c['limit']):
        row=p.episode(ep,s,arm,L,None,cfg,c,h,centers,False,mj)
    if rows[-1][0]!=s.steps:save(s.steps)
    a=np.asarray(rows,dtype='<f8')
    assert a.shape[1]==24 and np.isfinite(a).all()
    with (ep/'surface.npy').open('xb') as fp:np.save(fp,a,allow_pickle=False)
    row['hashes']['surface.npy']=fixed.sha(ep/'surface.npy')
    return row

def probe_check(L,d,x,c,s,h,mj):
    args=dict(theta=d['theta'],gain=d['gain'],w=ZERO)
    q=Actor(L,'ref',None,None,args)
    u=q.command(0,x,None,None)
    prior=old.Actor(L,'ref',None,None,args)
    np.testing.assert_array_equal(u,prior.command(0,x,None,None))
    assert not s.steps and not s.env._collision() and p.zero.body_bounds(s.env)['inside']
    assert len(pairs(s.env.model,c))==(26 if c['kind']=='wall' else 78)
    got=snapshot(mj,s.env.model,mj.MjData(s.env.model),pairs(s.env.model,c),s.env.data.qpos,True)
    assert got[0]>0
    seen=p.expose(s,[s.env.model.geom(n).id for n in p.NAMES],mj)
    assert (seen>=0).any()==(c['kind']=='crossing')
    # Same prefix with arbitrary caller geometry. No geometry enters the actor.
    q2=Actor(L,'ref',None,None,args)
    np.testing.assert_array_equal(u,q2.command(0,x,np.zeros(3),np.ones((5,2))))
    actions=[]
    for sign in [-1,1]:
        aq=Actor(L,'probe',None,None,dict(args,w=[sign*.6]*8))
        actions.append(aq.command(0,x,None,None).tolist())
    if c['kind']=='wall':assert actions[0]!=actions[1]
    return dict(first=u.tolist(),surface=got,probe=actions,visible=len(set(seen[seen>=0])))

def native(work,d,role,i=None):
    check=role in ('zero','verify')
    tasks=[(k,'ref') for k in sorted(d['cards'])] if check else d['jobs'][role][i::16]
    proof=None if check else end('verify')
    fit=end('fit') if role=='test' else None
    if fit:assert read(OUT/'test/FIT_SEAL.json')['fit']==fixed.sha(OUT/'fit/RESULT.json')
    result={}
    with ExitStack() as stack:
        L,N=l.bind(stack,work,pilot.CPU)
        fixed.base.frozen_native_setup.install(None)
        import mujoco as mj
        if check:
            for f in ['mj_step','mj_step1','mj_step2']:stack.enter_context(patch.object(mj,f,base.core.forbid))
        stack.enter_context(patch.object(p,'Actor',Actor))
        guard();N.start(pilot.CPU-8,time.time()+1790);stack.callback(N.close)
        for j,(key,arm) in enumerate(tasks):
            guard();c=d['cards'][key];h,centers=motion(c)
            ep=work/str(j);ep.mkdir()
            write(ep/'ATTEMPT.json',dict(key=key,arm=arm,cap=0 if check else CAP))
            with patch.object(p.sc,'layout',lambda m,z:layout(m,z,h)):
                s,v=p.sc.opened(d,key,N.worker,guard,ep)
            try:
                if check:
                    result[key]=dict(reset=v,**probe_check(L,d,s.packet().copy(),c,s,h,mj))
                else:
                    assert v==proof[key]['reset']
                    cfg=dict(theta=d['theta'],gain=d['gain'],w=weights(d,key,arm,fit))
                    row=measured(ep,s,arm,L,cfg,c,h,centers,mj)
                    row['key']=key
                    write(ep/'DONE.json',row);result[str(j)]=row
            finally:s.close()
    if role=='verify':assert result==end('zero')
    return result

def run(role):
    guard();cal.resource()
    if role=='prepare':return register()
    d=read(AUTH);leases.verify_inputs(d)
    assert d['checks']==policy.tests() and d['cards']==cards() and d['jobs']==schedule(cards())
    assert d['noise']==noise(cards()) and d['limits']==LIMIT
    assert sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())<d['max_bytes']-2**20
    if role=='close':
        a=end('audit')
        assert a['state']=='AUDIT_PASS' and not a['missing']
        exited(OUT,AUTH)
        bundle=list(dict.fromkeys([AUTH,*files(),*sorted(f for f in OUT.rglob('*') if f.is_file())]))
        assert sum(f.stat().st_size for f in bundle)<d['max_bytes']-2**20
        t.receipt(bundle,OUT/'LOCAL_READBACK.json')
        print('READBACK',len(bundle),a['eligible'],flush=True);return
    if role!='zero':
        if role=='audit' and not end('fit')['feasible']:
            assert not (OUT/'test').exists()
        else:end(ROLES[ROLES.index(role)-1])
    work=OUT/role
    def execute():
        if role in ('zero','verify'):return native(work,d,role)
        if role in ('train','test'):
            if role=='test':
                assert end('fit')['feasible']
                write(work/'FIT_SEAL.json',dict(fit=fixed.sha(OUT/'fit/RESULT.json')))
            slots=smt.supervise(work,d,role,HERE)
            return [slots[j%16][str(j//16)] for j in range(len(d['jobs'][role]))]
        import t956_audit as review
        return review.offline(sys.modules[__name__],work,d,role)
    result=l.record(work,execute)
    print(role,'PASS',result.get('eligible',result.get('feasible',len(result))) if isinstance(result,dict) else len(result),flush=True)

if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':
        assert sys.argv[2] in ('train','test')
        smt.worker(sys.argv[2],int(sys.argv[3]),native)
    else:
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(sys.argv[1])
