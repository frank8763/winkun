"""Independent speed-domain checks."""
from t917_learn import *
import t917_learn as l
import t935_team as smt
import t935_frozen as frozen
HERE=Path(__file__).resolve()
OUT=pilot.OUT=fixed.RUNS/'t938_speedcheck'
AUTH=pilot.AUTH=base.DOC/'T938_SPEEDCHECK_AUTHORIZATION.json'
PROTO=base.DOC/'T938_SPEEDCHECK_PROTOCOL.md'
ROLES=['prepare','zero','verify','measure','audit','close']
import t938_speed as speed
def cards():
    out={}
    for i,(mode,vel) in enumerate([('head',.73),('cross',.67),('away',.82),('slow',.16)]):
        for side,sign in enumerate([1,-1]):
            x=-2.734-.107*i-.036*side;y=.547+.25*i-.6*side
            if mode=='head':ox,oy,dx,dy=3.08,.12,-1.8,.12
            elif mode=='away':ox,oy,dx,dy=1.96,.96,4.2,2.45
            elif mode=='cross':ox,oy,dx,dy=.97,2.32,.97,-2.32
            else:ox,oy,dx,dy=1.72,1.93,1.72,-1.93
            m=dict(origin_xy=[x+ox,y+sign*oy],dest=[x+dx,y+sign*dy],speed=vel,radius_m=.28,moving_geom=scene.POST)
            for a in ['old','new']:out[a+str(side)+mode]=dict(pose=[x,y,0.],goal=[x+2.57,y],motion=m,limit=20000)
    return out
def register():
    assert not AUTH.exists() and not OUT.exists()
    t.check_receipt(fixed.RUNS/'t937_mit/LOCAL_READBACK.json')
    src=base.DOC/'T935_PANEL_AUTHORIZATION.json';prev=read(src)
    d=y.provenance(cards(),[y.AUTH,l.AUTH]+[base.DOC/('T'+n+'_AUTHORIZATION.json') for n in ['920_PAIR','921_DELAY','923_WINDOW','924_JOINT','927_TRIO','928_TRIAL','931_REFRESH','934_TRIAL']])
    d['inputs'].update(prev['inputs'])
    for path in [HERE,PROTO,Path(speed.__file__),src,Path(smt.__file__),Path(frozen.__file__)]:
        d['inputs'][base.pin(path)]=fixed.sha(path)
    d.update(keys=sorted(d['cards']),theta=prev['theta'],maximum=320000,cpus=smt.topology(),roles=ROLES,actor='paired')
    leases.verify_inputs(d);guard();write(AUTH,d);OUT.mkdir();print('registered')
def model(L,k,d):return (speed if k.startswith('new') else frozen).make(L,d['theta'])
def native(work,d,role,i=None):
    probe=role in ('zero','verify')
    with ExitStack() as stack:
        L,N=l.bind(stack,work,pilot.CPU)
        fixed.base.frozen_native_setup.install(None)
        import mujoco as mj
        if probe:
            for f in ['mj_step','mj_step1','mj_step2']:stack.enter_context(patch.object(mj,f,base.core.forbid))
        stack.enter_context(patch.object(base.ref,'motion_xy',scene.xy))
        guard();N.start(pilot.CPU-8,time.time()+1790);stack.callback(N.close)
        proofs={}
        for k in d['keys'] if probe else [d['keys'][i]]:
            guard();c=d['cards'][k];dest=work/k;dest.mkdir()
            write(dest/'ATTEMPT.json',dict(key=k,actor=d['actor'],limit=0 if probe else c['limit']))
            s,v=scene.opened(d,k,N.worker,guard,dest)
            try:
                assert y.zero.body_bounds(s.env)['inside'] and not s.steps
                post=base.ref.MovingCylinder(s.env,c['motion'],mj)
                post.check_readback(s.env.data,0)
                ranges,hits=base.ref.exposure(post);base.equal(ranges,s.packet()[:48])
                q=model(L,k,d)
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
                rec=dict(key=k,steps=s.steps,outcome=pilot.outcome(z['flags']),clock=s.env.data.time,
                    contacts=z['contacts'].tolist(),hashes={n:fixed.sha(dest/n) for n in ('trace.npz','physics.f64','steps.u8','ATTEMPT.json')})
                write(dest/'DONE.json',rec);return rec
            finally:s.close()
        if role=='verify':
            assert proofs==end('zero')
            for k in proofs:assert proofs[k]==proofs['old'+k[3:]]
        return proofs
def audit(work,d):
    proof=end('verify');assert proof==end('zero')
    raw=end('measure');assert len(raw)==16
    total=0;rows={}
    with ExitStack() as stack:
        L,_=l.bind(stack,work,14);sys.argv[1]='audit'
        for j,(k,row) in enumerate(zip(d['keys'],raw,strict=True)):
            guard();c=d['cards'][k];ep=OUT/'measure'/f'slot{j}'/k
            assert row==end(f'measure/slot{j}') and row['key']==k
            assert read(ep/'ATTEMPT.json')==dict(key=k,actor=d['actor'],limit=c['limit'])
            a,z=y.check_trace(ep,row,c,proof[k]['reset']);total+=len(a)
            assert np.array_equal(z['actions'][0],proof[k]['first']) and row['contacts']==z['contacts'].tolist()
            q=model(L,k,d);l.replay(q,L,z,guard)
            u,b=np.nonzero(z['hits']);pos=z['poses'][u]
            ang=pos[:,2]+policy.ANG[b]
            rays=pos[:,:2]+.48*np.c_[np.cos(pos[:,2]),np.sin(pos[:,2])]+6*z['states'][u,b,None]*np.c_[np.cos(ang),np.sin(ang)]
            centers=np.vstack([c['motion']['origin_xy'],a[:,7:]])[u*100]
            np.testing.assert_allclose(np.linalg.norm(rays-centers,axis=1),c['motion']['radius_m'],atol=5e-6,rtol=0)
            rows[k]=dict(outcome=row['outcome'],steps=len(a),active=int(np.any(np.array(q.extra)!=0,axis=1).sum()),peak=float(max(q.risk)),seen=int(z['hits'].any(1).sum()),contacts=row['contacts'],sha=row['hashes']['physics.f64'])
    counts={mode:{m:sum(k.startswith(mode) and v['outcome']==m for k,v in rows.items()) for m in ['arrival','collision','timeout','boundary']} for mode in ['old','new']}
    assert total<=d['maximum']
    same=[k[3:] for k in rows if k.startswith('new') and rows[k]['sha']==rows['old'+k[3:]]['sha']]
    return dict(state='AUDIT_PASS',physics=total,missing=0,rows=rows,counts=counts,same=same)
def run(role):
    guard()
    if role=='prepare':return register()
    d=read(AUTH);leases.verify_inputs(d);guard()
    if role!='zero':end(ROLES[ROLES.index(role)-1])
    if role=='close':
        t.receipt([HERE,AUTH,PROTO,*sorted(f for f in OUT.rglob('*') if f.is_file())],OUT/'LOCAL_READBACK.json');return
    work=OUT/role
    def execute():
        if role in ('zero','verify'):return native(work,d,role)
        if role=='audit':return audit(work,d)
        return smt.supervise(work,d,role,HERE)
    result=l.record(work,execute)
    print(role,'PASS',result['counts'] if role=='audit' else len(result),flush=True)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':smt.worker(sys.argv[2],int(sys.argv[3]),native)
    else:
        guard()
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(sys.argv[1])
