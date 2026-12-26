"""Two bounded, antithetic episode-level policy gradient updates and paired test."""
import t916_yield as y
import t917_risk as policy
import subprocess
from t916_yield import pilot,base,core,scene,side,t,fixed,leases,read,write,Path,sys,os,math,np,fcntl,patch,time,hashlib,ExitStack,traceback,guard
HERE=Path(__file__).resolve()
OUT=fixed.RUNS/'t917_risk'
AUTH=base.DOC/'T917_RISK_AUTHORIZATION.json'
PROTO=base.DOC/'T917_RISK_PROTOCOL.md'
ROLES=['prepare','zero','verify','round1','round2','test','audit','close']
pilot.OUT=OUT;pilot.AUTH=AUTH
end=pilot.end
def cards():
    out={}
    for g,(x,y0,dist,ox,width,vel) in enumerate([(-3.78,-2.35,2.15,1.52,1.90,.165),(-2.65,.31,2.28,1.74,2.25,.17),(-1.91,-.93,2.32,1.66,2.16,.16)]):
        for j,name in enumerate(['left','right','oblique','away']):
            b=y0+.13*j
            sx=x-.17*j
            sy=[1.,-1.,(-1.)**g,1.][j]
            if j<2:org=(ox,sy*width);dest=(ox,-sy*width)
            elif j==2:org=(ox+.85,sy*.90);dest=(-1.,-sy*.62)
            else:org=(ox,.52);dest=(ox+2.7,1.6)
            motion=dict(moving_geom=scene.POST,radius_m=[.26,.315,.29][g],origin_xy=[sx+org[0],b+org[1]],dest=[sx+dest[0],b+dest[1]],speed=vel)
            out[str(g)+'_'+name]=dict(pose=[sx,b,0.],goal=[sx+dist,b],motion=motion,limit=20000)
    return out

def register():
    assert not OUT.exists() and not AUTH.exists()
    t.check_receipt(y.OUT/'LOCAL_READBACK.json')
    assert read(y.OUT/'audit/RESULT.json')['eligible']
    d=y.provenance(cards(),[y.AUTH])
    for f in [HERE,PROTO,Path(policy.__file__),y.OUT/'LOCAL_READBACK.json',y.OUT/'audit/RESULT.json']:
        d['inputs'][base.pin(f)]=fixed.sha(f)
    d.update(roles=ROLES,initial=[0.,1.],scale=1.25,maximum=480000,limit=24)
    leases.verify_inputs(d);guard()
    write(AUTH,d);OUT.mkdir()
    print('registered',d['min_gap'],flush=True)

def jobs(d,role,theta):
    group=ROLES.index(role)-3
    return [(k,float(u)) for k in d['cards'] if int(k[0])==group for u in ([0.,theta] if role=='test' else [theta-1.25,theta+1.25])]

def update(rows,theta,mult,cold=False):
    costs=[int(r['outcome'] in ('collision','boundary')) for r in rows]
    rate=sum(costs)/8.
    lam=max(0.,mult+rate-1/24)
    if cold:
        J=np.array([{'arrival':1.,'timeout':-.5,'collision':-1.,'boundary':-1.}[r['outcome']]-r['clock']/400 for r in rows])
        g=float(np.mean(np.diff((J-lam*np.array(costs)).reshape(4,2),axis=1))/2.5)
    else:
        vals=[(1. if r['outcome']=='arrival' else (-1. if bad else -.5))-.1*r['steps']/20000-lam*bad for r,bad in zip(rows,costs)]
        g=sum(vals[i+1]-vals[i] for i in range(0,8,2))/10.
    return dict(theta=min(2.,max(0.,theta+2*g)),multiplier=lam,gradient=g,rate=rate)
def prior(role):
    if role=='round1':return 0.,1.
    old=end(ROLES[ROLES.index(role)-1])['update']
    return old['theta'],old['multiplier']

def bind(stack,work,cpu):
    write(work/'INPUT_CONTRACT.json',dict(tasks={}))
    sys.path.insert(0,str(base.ref.GEOMETRY.parent))
    sys.argv[:]=[str(HERE),'worker',work.name,str(cpu)]
    (work/f'LEASE_{cpu}.u8').write_bytes(bytes([cpu]))
    core.rr.folder=lambda n:work
    C,L,N,_=core.rr.live_bind(stack,cpu)
    C.OUT=C.DOC=work
    return L,N

def native(work,d,role,i=None):
    probe=role in ('zero','verify')
    with ExitStack() as stack:
        L,N=bind(stack,work,pilot.CPU)
        fixed.base.frozen_native_setup.install(None)
        import mujoco as mj
        if probe:
            for f in ['mj_step','mj_step1','mj_step2']:stack.enter_context(patch.object(mj,f,base.core.forbid))
        stack.enter_context(patch.object(base.ref,'motion_xy',scene.xy))
        guard();N.start(pilot.CPU-8,time.time()+1790);stack.callback(N.close)
        proofs={}
        for k,theta in ([(k,0.) for k in d['cards']] if probe else [jobs(d,role,prior(role)[0])[i]]):
            guard();c=d['cards'][k]
            dest=work/k;dest.mkdir()
            write(dest/'ATTEMPT.json',dict(key=k,theta=theta,limit=0 if probe else c['limit']))
            s,v=scene.opened(d,k,N.worker,guard,dest)
            try:
                assert y.zero.body_bounds(s.env)['inside'] and not s.steps
                post=base.ref.MovingCylinder(s.env,c['motion'],mj)
                post.check_readback(s.env.data,0)
                ranges,hits=base.ref.exposure(post)
                base.equal(ranges,s.packet()[:48]);assert hits.any()
                q=policy.make(L,theta)
                if probe:
                    base.set_stream(q,None)
                    with L.torch.no_grad():first=q.step(L.torch.from_numpy(s.packet()[None]),None)[0][0].tolist()
                    assert q.risk==[0.]
                    proofs[k]=dict(reset=v,first=first)
                    continue
                assert v==end('verify')[k]['reset']
                with (dest/'steps.u8').open('xb',buffering=0) as ledger,(dest/'physics.f64').open('xb') as phys:
                    z=base.collect(s,q,L,None,c['limit'],guard,ledger,phys,c['motion'],([-7.5]*2,[7.5]*2))
                with (dest/'trace.npz').open('xb') as f:np.savez_compressed(f,**z,risk=q.risk)
                rec=dict(key=k,theta=theta,steps=s.steps,outcome=pilot.outcome(z['flags']),clock=s.env.data.time,
                    active=int(np.sum(np.array(q.risk)>.5)),hashes={n:fixed.sha(dest/n) for n in ('trace.npz','physics.f64','steps.u8','ATTEMPT.json')})
                write(dest/'DONE.json',rec)
                return rec
            finally:s.close()
        if role=='verify':assert proofs==end('zero')
        return proofs

def supervise(work,d,role,entry):
    assert end('zero')==end('verify')
    guard()
    while not set(range(8,16))<=leases.resource_sample()[0]:
        assert time.monotonic()-pilot.start<1200;time.sleep(.5)
    procs=[]
    with ExitStack() as stack:
        try:
            for j in range(8):
                f=stack.enter_context((work/f'role{j}.log').open('xb'))
                procs.append(subprocess.Popen(['taskset','-c',str(8+j),sys.executable,'-B',str(entry),'worker',role,str(j)],stdout=f,stderr=f))
            while any(p.poll() is None for p in procs):
                if time.monotonic()-pilot.start>1790 or any(p.poll() not in (None,0) for p in procs):
                    (pilot.OUT/'STOP').touch(exist_ok=True)
                time.sleep(.4)
        finally:
            codes=[p.wait() for p in procs]
    assert not any(codes),codes
    guard()
    return [end(f'{role}/slot{j}') for j in range(8)]
def record(work,fn):
    work.mkdir()
    write(work/'START.json',dict(pid=os.getpid(),ticks=fixed.base.service.startticks(os.getpid()),auth=fixed.sha(pilot.AUTH),cpu=pilot.CPU))
    try:
        result=fn()
        guard()
        write(work/'RESULT.json',result);write(work/'END.json',dict(state='PASS',seconds=time.monotonic()-pilot.start,wait=pilot.wait))
        return result
    except BaseException:
        write(work/'FAILED.json',dict(error=traceback.format_exc(),recorded_steps=sum(p.stat().st_size for p in work.rglob('steps.u8'))))
        raise

def worker(role,i,fn):
    pilot.CPU=8+i
    guard()
    parent=read(pilot.OUT/role/'START.json')
    assert parent['pid']==os.getppid() and fixed.base.service.startticks(parent['pid'])==parent['ticks']
    assert parent['auth']==fixed.sha(pilot.AUTH)
    work=pilot.OUT/role/f'slot{i}'
    record(work,lambda:fn(work,read(pilot.AUTH),role,i))

def replay(q,L,z,guard):
    base.set_stream(q,None);h=None
    with L.torch.no_grad():
        for j,x in enumerate(z['states']):
            guard()
            u,_,h,_=q.step(L.torch.from_numpy(x[None]),h)
            assert np.array_equal(u[0].numpy(),z['actions'][j])
            for f,g in [('location','locations'),('raw','raw_actions')]:
                assert np.array_equal(q.tape[-1][g],z[f][j])
    assert np.array_equal(q.risk,z['risk'])
    assert np.array_equal(z['location'],z['raw'])
def audit(work,d):
    proof=end('verify');assert proof==end('zero')
    total=0;theta=0.;mult=1.;summary={}
    with ExitStack() as stack:
        L,_=bind(stack,work,14);sys.argv[1]='audit'
        for role in ['round1','round2','test']:
            rows=end(role)['rows'];assert len(rows)==8
            for j,((k,coeff),row) in enumerate(zip(jobs(d,role,theta),rows,strict=True)):
                guard()
                assert row==end(f'{role}/slot{j}') and row['key']==k and abs(row['theta']-coeff)<1e-10
                ep=OUT/role/f'slot{j}'/k;c=d['cards'][k]
                assert read(ep/'ATTEMPT.json')==dict(key=k,theta=row['theta'],limit=c['limit'])
                a,z=y.check_trace(ep,row,c,proof[k]['reset']);total+=len(a)
                assert np.array_equal(z['actions'][0],proof[k]['first'])
                assert int((z['risk']>.5).sum())==row['active']
                replay(policy.make(L,row['theta']),L,z,guard)
            summary[role]=[r['outcome'] for r in rows]
            if role!='test':
                u=update(rows,theta,mult,True)
                saved=end(role)['update']
                for k in u:assert abs(u[k]-saved[k])<1e-10
                theta,mult=u['theta'],u['multiplier']
    b=summary['test'][::2];c=summary['test'][1::2]
    ok=theta>0 and c.count('arrival')>b.count('arrival') and c.count('collision')<b.count('collision') and c.count('timeout')<=b.count('timeout') and all(a!='arrival' or m=='arrival' for a,m in zip(b,c)) and all('boundary' not in v for v in summary.values())
    assert total<=d['maximum']
    return dict(state='AUDIT_PASS',missing=0,physics=total,cold_steps=0,updates=2,theta=end('round2')['update']['theta'],baseline=b,candidate=c,eligible=ok,summary=summary)

def run(role):
    guard()
    if role=='prepare':return register()
    d=read(AUTH);leases.verify_inputs(d)
    assert d['roles']==ROLES and d['cards']==cards()
    if role!='zero':end(ROLES[ROLES.index(role)-1])
    if role=='close':
        t.receipt([HERE,AUTH,PROTO,Path(policy.__file__),*sorted(f for f in OUT.rglob('*') if f.is_file())],OUT/'LOCAL_READBACK.json')
        return
    work=OUT/role
    def execute():
        if role in ('zero','verify'):return native(work,d,role)
        if role=='audit':return audit(work,d)
        rows=supervise(work,d,role,HERE)
        result=dict(rows=rows)
        if role!='test':result['update']=update(rows,*prior(role))
        return result
    result=record(work,execute)
    print(role,'PASS',result if role=='audit' else (result.get('update'),[r['outcome'] for r in result.get('rows',[])]),flush=True)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':worker(sys.argv[2],int(sys.argv[3]),native)
    else:
        guard()
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(sys.argv[1])
