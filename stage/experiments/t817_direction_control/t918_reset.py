"""Single frozen regression of the trained drive head against all original T502 resets."""
import t917_learn as l
from t917_learn import policy,pilot,base,core,side,t,fixed,leases,read,write,Path,sys,os,math,np,fcntl,patch,time,hashlib,ExitStack,traceback,guard,end
HERE=Path(__file__).resolve()
OUT=fixed.RUNS/'t918_reset'
AUTH=base.DOC/'T918_RESET_AUTHORIZATION.json'
PROTO=base.DOC/'T918_RESET_PROTOCOL.md'
ROLES=['prepare','zero','verify','measure','audit','close']
pilot.OUT=OUT;pilot.AUTH=AUTH
OLD=side.OUT/'CHECKED_RESULTS.json'
def register():
    assert not OUT.exists() and not AUTH.exists()
    old=fixed.RUNS/'t918_panel/zero'
    fail=read(old/'FAILED.json');start=read(old/'START.json')
    assert fail['recorded_steps']==0 and 'bvh_aabb' in fail['error'] and fixed.base.service.startticks(start['pid'])!=start['ticks']
    original=read(base.DOC/'T918_PANEL_AUTHORIZATION.json')
    leases.verify_inputs(original)
    for folder in [l.OUT,side.OUT]:
        t.check_receipt(folder/'LOCAL_READBACK.json')
    a=read(l.OUT/'audit/RESULT.json')
    assert a['eligible'] and a['state']=='AUDIT_PASS'
    design=read(side.DESIGN)
    motion={row['id']:row['motion'] for b in base.window.BLOCKS for row in base.window.configuration(b)[1]}
    jobs=sum([design['blocks'][k] for k in design['order']],[])
    assert len(jobs)==len({(j['task'],j['environment']) for j in jobs})==48
    assert sum(j['limit'] for j in jobs)==2921200 and set(motion)==set(design['cards'])
    slots=[[j for j in jobs if j['task'].startswith(f't502_field_sector{i}_')] for i in range(8)]
    assert all(len(v)==6 for v in slots)
    pins=dict(read(l.AUTH)['inputs'])
    for f in [l.AUTH,HERE,PROTO,OLD,side.OUT/'LOCAL_READBACK.json',l.OUT/'LOCAL_READBACK.json',l.OUT/'audit/RESULT.json',side.DESIGN,base.window.PANEL,base.window.ENTRY]:
        pins[base.pin(f)]=fixed.sha(f)
    for f in [base.DOC/'T918_PANEL_AUTHORIZATION.json',base.DOC/'T918_PANEL_PROTOCOL.md',HERE.with_name('t918_panel.py'),old/'FAILED.json',old/'START.json']:
        pins[base.pin(f)]=fixed.sha(f)
    d=dict(inputs=pins,slots=slots,theta=a['theta'],motion=motion,roles=ROLES,maximum=2921200)
    assert all(d[k]==original[k] for k in d if k!='inputs')
    leases.verify_inputs(d);guard()
    write(AUTH,d);OUT.mkdir();print('registered',flush=True)

def native(work,d,role,i=None):
    probe=role in ('zero','verify')
    with ExitStack() as stack:
        L,N=l.bind(stack,work,pilot.CPU)
        fixed.base.frozen_native_setup.install(None)
        import mujoco as mj
        if probe:
            for f in ['mj_step','mj_step1','mj_step2']:stack.enter_context(patch.object(mj,f,base.core.forbid))
        stack.enter_context(patch.object(base.ref,'motion_xy',base.window.motion_xy))
        guard();N.start(pilot.CPU-8,time.time()+1790);stack.callback(N.close)
        design=read(side.DESIGN);result={}
        q=policy.make(L,d['theta'])
        for j,job in enumerate(sum(d['slots'],[]) if probe else d['slots'][i]):
            guard();k=job['task'];env=job['environment'];label=k+'_'+env
            ep=work/label;ep.mkdir()
            write(ep/'ATTEMPT.json',dict(job=job,theta=d['theta'],probe=probe))
            s,v=base.open_session(design,k,N.worker,guard,ep)
            try:
                motion=d['motion'][k] if env=='dynamic' else None
                delta=None
                if motion:
                    post=base.ref.MovingCylinder(s.env,motion,mj)
                    if probe:base.window.phase_checks(post)
                    model=s.env.model
                    actual=s.env.data.geom_xpos[post.geom]
                    assert np.array_equal(actual[:2],base.window.motion_xy(motion,0))
                    delta=(actual-model.bvh_aabb[post.leaf,:3]).tolist()
                    assert max(map(abs,delta))<1e-6,delta
                    if probe:
                        tree=model.bvh_aabb.copy()
                        try:
                            post.place(0);post.check_readback(s.env.data,0)
                        finally:post.restore()
                        assert np.array_equal(tree,model.bvh_aabb)
                    base.equal(base.ref.exposure(post)[0],s.packet()[:48])
                if probe:
                    base.set_stream(q,None)
                    with L.torch.no_grad():u=q.step(L.torch.from_numpy(s.packet()[None]),None)[0][0].tolist()
                    result[label]=dict(reset=v,first=u,leaf_delta=delta)
                    assert q.risk==[0.] and not s.steps and not s.env.data.time
                    continue
                assert v==end('verify')[label]['reset'] and delta==end('verify')[label]['leaf_delta']
                with (ep/'steps.u8').open('xb',buffering=0) as ledger,(ep/'physics.f64').open('xb') as phys:
                    z=base.collect(s,q,L,None,job['limit'],guard,ledger,phys,motion,([-7.5]*2,[7.5]*2))
                with (ep/'trace.npz').open('xb') as f:np.savez_compressed(f,**z,risk=q.risk)
                rec=dict(job=job,steps=s.steps,outcome=pilot.outcome(z['flags']),clock=s.env.data.time,
                    active=int(np.count_nonzero(q.risk)),contacts=z['contacts'].tolist(),hashes={n:fixed.sha(ep/n) for n in ('trace.npz','physics.f64','steps.u8','ATTEMPT.json')})
                write(ep/'DONE.json',rec);result[label]=rec
                print(label,rec['steps'],rec['outcome'],rec['active'],flush=True)
            finally:s.close()
        if role=='verify':assert result==end('zero')
        return result

def audit(work,d):
    proof=end('verify');assert proof==end('zero')
    raw=end('measure');orig=read(OLD)['table']
    total=0;rows={};stats={}
    with ExitStack() as stack:
        L,_=l.bind(stack,work,14);sys.argv[1]='audit'
        q=policy.make(L,d['theta'])
        for i,slot in enumerate(d['slots']):
            assert end(f'measure/slot{i}')==raw[i]
            for job in slot:
                guard();k=job['task'];env=job['environment'];label=k+'_'+env
                ep=OUT/'measure'/f'slot{i}'/label;rec=raw[i][label];old=orig[k][env]['new']
                assert rec==read(ep/'DONE.json') and read(ep/'ATTEMPT.json')==dict(job=job,theta=d['theta'],probe=False)
                for f,h in rec['hashes'].items():assert fixed.sha(ep/f)==h
                with np.load(ep/'trace.npz') as f:z=dict(f)
                a=np.fromfile(ep/'physics.f64','<f8').reshape(-1,9);n=len(a);total+=n
                assert rec['job']==job and n==rec['steps']==z['counts'].sum() and n<=job['limit'] and abs(rec['clock']-.002*n)<1e-8
                assert (ep/'steps.u8').read_bytes()==bytes([1])*n and np.isfinite(a).all()
                assert not a[:-1,3:7].any() and np.array_equal(a[-1,3:7],z['flags'])
                assert np.array_equal(np.abs(a[:,:2]).max(axis=1)>7.5,a[:,6])
                assert np.array_equal(np.linalg.norm(a[:,:2]-z['goal'],axis=1)<=.20,a[:,4])
                assert bool(a[-1,5])==(n==job['limit']) and bool(a[-1,3])==bool(z['contacts'].size)
                assert rec['contacts']==z['contacts'].tolist() and np.array_equal(z['last_pose'],a[-1,:3])
                assert np.array_equal(z['poses'][1:],a[99:-1:100,:3]) and len(z['actions'])==(n+99)//100
                v=proof[label]['reset']
                assert fixed.reset_values(z['states'][0],z['initial'],str(z['scene']),z['goal'])=={k:v[k] for k in ('scene_sha256','integration_sha256','initial120_sha256','goal_xy')}
                assert np.array_equal(z['poses'][0],v['actual_execution_pose']) and np.array_equal(z['actions'][0],proof[label]['first'])
                assert np.array_equal(z['states'][1:,117:119],z['actions'][:-1])
                hits=0
                if env=='dynamic':
                    m=d['motion'][k]
                    np.testing.assert_allclose(a[:,7:],base.window.positions(m,np.arange(1,n+1)),rtol=0,atol=1e-12)
                    j,beam=np.nonzero(z['hits']);p=z['poses'][j]
                    ang=p[:,2]+policy.ANG[beam]
                    ray=p[:,:2]+.48*np.c_[np.cos(p[:,2]),np.sin(p[:,2])]+6*z['states'][j,beam,None]*np.c_[np.cos(ang),np.sin(ang)]
                    centers=np.vstack([m['origin_xy'],a[:,7:]])[j*100]
                    np.testing.assert_allclose(np.linalg.norm(ray-centers,axis=1),m['radius_m'],atol=5e-6,rtol=0)
                    hits=int(z['hits'].any(axis=1).sum())
                else:assert not a[:,7:].any()
                verdict=next(v for v,j in [('collision',3),('boundary',6),('arrival',4),('timeout',5)] if a[-1,j])
                assert rec['outcome']==verdict and rec['active']==np.count_nonzero(z['risk'])
                l.replay(q,L,z,guard)
                path=fixed.ROOT/old['trace']
                with np.load(path) as f:same=np.array_equal(z['actions'],f['actions'])
                rows[label]=dict(task=k,environment=env,old=old['outcome'],new=verdict,steps=n,active=rec['active'],hits=hits,
                    contacts=rec['contacts'],commands_equal=same,physics_equal=fixed.sha(path.parent/'physics.f64')==rec['hashes']['physics.f64'])
    assert total<=d['maximum'] and len(rows)==48
    for env in ('static','dynamic'):
        part=[v for v in rows.values() if v['environment']==env]
        assert len(part)==24 and sum(v['old']=='arrival' for v in part)==23
        stats[env]=dict(retained=sum(v['old']==v['new']=='arrival' for v in part),short_medium=sum(v['new']=='arrival' and not v['task'].endswith('3') for v in part),
                       **{name:sum(v['new']==name for v in part) for name in ['arrival','collision','timeout','boundary']})
    eligible=all(s['retained']==23 and s['short_medium']==16 and not s['timeout']+s['boundary'] for s in stats.values())
    return dict(state='AUDIT_PASS',physics=total,cold_steps=0,optimizer=0,missing=0,stats=stats,rows=rows,eligible=eligible)

def run(role):
    guard()
    if role=='prepare':return register()
    d=read(AUTH);leases.verify_inputs(d);guard()
    if role!='zero':end(ROLES[ROLES.index(role)-1])
    if role=='close':
        t.receipt([HERE,AUTH,PROTO,*sorted(f for f in OUT.rglob('*') if f.is_file())],OUT/'LOCAL_READBACK.json')
        return
    work=OUT/role
    def execute():
        if role in ('zero','verify'):return native(work,d,role)
        if role=='audit':return audit(work,d)
        return l.supervise(work,d,role,HERE)
    result=l.record(work,execute)
    print(role,'PASS',result['stats'] if role=='audit' else len(result),flush=True)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':l.worker(sys.argv[2],int(sys.argv[3]),native)
    else:
        guard()
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(sys.argv[1])
