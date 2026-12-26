"""Training-only actuator qualification. Never feed the fixed commands to a learner."""
import t913_pilot as pilot
from t913_pilot import base,core,scene,side,t,fixed,leases,read,write,Path,sys,os,math,np,fcntl,patch,time,hashlib,ExitStack,traceback
import t904_reverse_native_zero as zero
HERE=Path(__file__).resolve()
OUT=fixed.RUNS/'t916_yield'
AUTH=base.DOC/'T916_YIELD_AUTHORIZATION.json'
PROTO=base.DOC/'T916_YIELD_PROTOCOL.md'
ROLES=['prepare','zero','verify','measure','audit','close']
ARMS=['straight','early','late','shift']
pilot.OUT=OUT
pilot.AUTH=AUTH
guard=pilot.guard
end=pilot.end
def cards():
    out={}
    for k,x,y,s in [('L',-2.094,-2.867,1),('R',-1.216,2.553,-1)]:
        m=dict(origin_xy=[x+1.55,y+2.016*s],dest=[x+1.55,y-2.016*s],speed=.18,radius_m=.24,moving_geom=scene.POST)
        out[k]=dict(pose=[x,y,0.],goal=[x+2.05,y],motion=m,limit=19000,sign=s)
    return out

def provenance(new,extra):
    docs=base.DOC
    sources=sorted(p for p in docs.glob('T*DESIGN.json') if '889'<=p.name[1:4]<='908')
    sources+=[docs/'T910_DIRECT_AUTHORIZATION.json',docs/'T913_DYNAMIC_PILOT_AUTHORIZATION.json',fixed.RUNS/'t915_pair/motion/RESULT.json',*extra]
    points=[]
    for f in sources:
        for c in read(f)['cards'].values():
            if 'job' in c:
                j=c['job'];points.extend([j['fullfield_start_pose'][:2],j['fullfield_goal_xy']])
            else:points.extend([c['pose'][:2],c['goal']])
    for v in read(core.trial.DESIGN)['roots'].values():points.extend([v['reset']['actual_execution_pose'][:2],v['reset']['goal_xy']])
    gap=min(math.dist(a,b) for c in new.values() for a in [c['pose'][:2],c['goal']] for b in points)
    assert gap>1e-6
    pins=dict(read(sources[len(sources)-2-len(extra)])['inputs'])
    for name in ['t915_pair','t913_dynamic']:
        folder=fixed.RUNS/name
        t.check_receipt(folder/'LOCAL_READBACK.json')
        sources.append(folder/'LOCAL_READBACK.json')
        for f in folder.rglob('START.json'):
            q=read(f);assert fixed.base.service.startticks(q['pid'])!=q['ticks']
    for f in [*sources,Path(pilot.__file__),HERE,zero.ENTRY,Path(core.rr.__file__),Path(fixed.base.frozen_native_setup.__file__)]:
        key=base.pin(f)
        if key in pins:assert pins[key]==fixed.sha(f)
        pins[key]=fixed.sha(f)
    return dict(inputs=pins,min_gap=gap,points_checked=len(points),cards=new)

def register():
    assert not OUT.exists() and not AUTH.exists()
    d=provenance(cards(),[])
    d['inputs'][base.pin(PROTO)]=fixed.sha(PROTO)
    d.update(roles=ROLES,jobs=[[k,a] for k in d['cards'] for a in ARMS],max_steps=152000,optimizer=0)
    leases.verify_inputs(d);guard()
    write(AUTH,d);OUT.mkdir()
    print('registered',d['min_gap'],flush=True)

class Input:
    def __init__(self,L,c,arm):
        self.L=L;self.s=c['sign'];self.arm=arm;self.tape=[]
    def reset_noise(self):pass
    def step(self,x,h):
        k=len(self.tape)
        pause=self.arm!='straight' and (50 if self.arm=='late' else 18)<=k<76
        turn=self.s*((k<18)-(76<=k<94)) if self.arm=='shift' else 0
        u=np.array([-1 if pause else .82,turn],dtype='f4')
        self.tape.append(dict(raw_actions=u.copy(),locations=u.copy()))
        return self.L.torch.from_numpy(u[None]),None,None,None

def native(work,d,role,L,N,stack):
    import mujoco as mj
    probe=role in ('zero','verify')
    if probe:
        for f in ['mj_step','mj_step1','mj_step2']:stack.enter_context(patch.object(mj,f,base.core.forbid))
    stack.enter_context(patch.object(base.ref,'motion_xy',scene.xy))
    stack.enter_context(patch.object(L.torch.nn.Module,'_call_impl',base.core.forbid))
    stack.enter_context(patch.object(L.torch.optim.Adam,'step',base.core.forbid))
    N.start(6,time.time()+1790);stack.callback(N.close)
    result={}
    if not probe:assert end('zero')==end('verify')
    for i,(k,arm) in enumerate([(k,'straight') for k in d['cards']] if probe else d['jobs']):
        guard();c=d['cards'][k]
        folder=work/str(i);folder.mkdir()
        write(folder/'ATTEMPT.json',dict(key=k,arm=arm,limit=0 if probe else c['limit']))
        s,v=scene.opened(d,k,N.worker,guard,folder)
        try:
            assert zero.body_bounds(s.env)['inside'] and v['native_steps']==0
            post=base.ref.MovingCylinder(s.env,c['motion'],mj)
            post.check_readback(s.env.data,0)
            ranges,hits=base.ref.exposure(post)
            base.equal(ranges,s.packet()[:48])
            assert hits.any() and not s.steps
            if probe:
                result[k]=v;continue
            assert v==end('zero')[k]
            with (folder/'steps.u8').open('xb',buffering=0) as ledger,(folder/'physics.f64').open('xb') as phys:
                z=base.collect(s,Input(L,c,arm),L,None,c['limit'],guard,ledger,phys,c['motion'],([-7.5]*2,[7.5]*2))
            with (folder/'trace.npz').open('xb') as f:np.savez_compressed(f,**z)
            rec=dict(key=k,arm=arm,steps=s.steps,outcome=pilot.outcome(z['flags']),clock=s.env.data.time,
                 hashes={n:fixed.sha(folder/n) for n in ('trace.npz','physics.f64','steps.u8','ATTEMPT.json')})
            write(folder/'DONE.json',rec);result[str(i)]=rec
            print(i,k,arm,s.steps,rec['outcome'],flush=True)
        finally:s.close()
    if role=='verify':assert end('zero')==result
    return result

def check_trace(ep,row,c,reset):
    for fn,h in row['hashes'].items():assert fixed.sha(ep/fn)==h
    assert read(ep/'DONE.json')==row
    with np.load(ep/'trace.npz') as f:z=dict(f)
    a=np.fromfile(ep/'physics.f64','<f8').reshape(-1,9);n=len(a)
    assert 0<n<=c['limit'] and n==row['steps']==z['counts'].sum() and abs(row['clock']-n*.002)<1e-8
    assert (ep/'steps.u8').read_bytes()==b'\1'*n and np.isfinite(a).all()
    assert not a[:-1,3:7].any() and np.array_equal(a[-1,3:7],z['flags'])
    assert np.array_equal(np.abs(a[:,:2]).max(axis=1)>7.5,a[:,6])
    assert np.array_equal(np.linalg.norm(a[:,:2]-c['goal'],axis=1)<=.20,a[:,4])
    assert bool(a[-1,5])==(n==c['limit'])
    assert bool(z['contacts'].size)==bool(a[-1,3]) and (not a[-1,3] or scene.POST in z['contacts'])
    assert np.array_equal(a[99:-1:100,:3],z['poses'][1:]) and np.array_equal(a[-1,:3],z['last_pose'])
    np.testing.assert_allclose(z['poses'][0],c['pose'],atol=1e-12,rtol=0)
    assert np.array_equal(z['goal'],c['goal'])
    np.testing.assert_allclose(a[:,7:],scene.positions(c['motion'],np.arange(1,n+1)),atol=1e-11,rtol=0)
    verdict=next(v for v,j in [('collision',3),('boundary',6),('arrival',4),('timeout',5)] if a[-1,j])
    assert verdict==row['outcome'] and len(z['actions'])==len(z['states'])==(n+99)//100
    for fld,vec in [('integration_sha256',z['initial']),('initial120_sha256',z['states'][0])]:
        assert hashlib.sha256(vec.tobytes()).hexdigest()==reset[fld]
    assert str(z['scene'])==reset['scene_sha256'] and np.array_equal(z['states'][1:,117:119],z['actions'][:-1])
    assert np.isfinite(z['states']).all() and np.array_equal(z['actions'],z['raw'].clip(-1,1).astype('f4'))
    return a,z

def audit(d,L):
    records=end('measure');proof=end('zero')
    assert proof==end('verify') and len(records)==8
    rows={};ok=True
    for i,(k,arm) in enumerate(d['jobs']):
        guard();c=d['cards'][k];row=records[str(i)];ep=OUT/'measure'/str(i)
        assert read(ep/'ATTEMPT.json')==dict(key=k,arm=arm,limit=c['limit']) and [row['key'],row['arm']]==[k,arm]
        a,z=check_trace(ep,row,c,proof[k])
        u=np.tile(np.array([.82,0.],'f4'),(len(z['actions']),1))
        if arm!='straight':u[50 if arm=='late' else 18:76,0]=-1.
        if arm=='shift':
            u[:18,1]=c['sign'];u[76:94,1]=-c['sign']
        assert np.array_equal(u,z['actions']) and np.array_equal(u,z['location'])
        metrics=dict(outcome=row['outcome'],seconds=len(a)*.002,min_centers=float(np.linalg.norm(a[:,:2]-a[:,7:],axis=1).min()))
        if arm=='straight':
            baseline=a;ok&=row['outcome']=='collision'
        if len(a)>=1800 and len(baseline)>=1800:
            metrics['lateral']=float((a[1799,1]-baseline[1799,1])*c['sign'])
        if arm in ['early','shift']:
            if len(a)>=10100:
                x=a[:,0]
                metrics.update(before=float((x[1799]-x[799])/2),coast=float((x[4299]-x[2799])/3),resume=float(x[10099]-x[7599]))
                ok&=metrics['resume']>.25 and row['outcome'] in ['arrival','timeout']
                if arm=='early':ok&=metrics['before']>0 and abs(metrics['coast'])<.5*metrics['before'] and row['outcome']=='arrival'
                else:ok&=metrics.get('lateral',0)>.02
            else:ok=False
        rows[k+'_'+arm]=metrics
    return dict(state='AUDIT_PASS',eligible=bool(ok),physics=sum(v['steps'] for v in records.values()),missing=0,optimizer=0,rows=rows)

def run(role):
    guard()
    if role=='prepare':return register()
    d=read(AUTH);leases.verify_inputs(d);guard()
    assert d['cards']==cards() and d['roles']==ROLES
    if role!='zero':end(ROLES[ROLES.index(role)-1])
    if role=='close':
        t.receipt([AUTH,PROTO,HERE,*sorted(f for f in OUT.rglob('*') if f.is_file())],OUT/'LOCAL_READBACK.json')
        print(end('audit'));return
    work=OUT/role;work.mkdir()
    write(work/'START.json',dict(pid=os.getpid(),ticks=fixed.base.service.startticks(os.getpid()),auth=fixed.sha(AUTH),cpu=14))
    try:
        with ExitStack() as stack:
            if role=='audit':result=audit(d,None)
            else:
                write(work/'INPUT_CONTRACT.json',dict(tasks={}))
                sys.path.insert(0,str(base.ref.GEOMETRY.parent))
                sys.argv[:]=[str(HERE),'worker',work.name,'14']
                (work/'LEASE_14.u8').write_bytes(bytes([14]))
                core.rr.folder=lambda n:work
                C,L,N,_=core.rr.live_bind(stack,14)
                C.OUT=C.DOC=work
                fixed.base.frozen_native_setup.install(None)
                result=native(work,d,role,L,N,stack)
            guard()
        assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<63*2**20
        write(work/'RESULT.json',result);write(work/'END.json',dict(state='PASS',seconds=time.monotonic()-pilot.start,wait=pilot.wait))
        print(role,'PASS',flush=True)
    except BaseException:
        write(work/'FAILED.json',dict(error=traceback.format_exc(),recorded_steps=sum(p.stat().st_size for p in work.rglob('steps.u8'))))
        raise

if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ROLES
    guard()
    with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(sys.argv[1])
