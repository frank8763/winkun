"""Paired MIT A0-A7 transfer. Existing simulations are immutable comparators."""
from t917_learn import *
import t917_learn as l
import t935_team as smt
import t935_frozen as frozen
HERE=Path(__file__).resolve()
OUT=pilot.OUT=fixed.RUNS/'t937_mit'
AUTH=pilot.AUTH=base.DOC/'T937_MIT_AUTHORIZATION.json'
PROTO=base.DOC/'T937_MIT_PROTOCOL.md'
ROLES=['prepare','zero','verify','measure','audit','close']
baseline=['t899_mit_report','t906_author','t908_same_plant','t911_rvo','t911_port']
def register():
    assert not AUTH.exists() and not OUT.exists()
    prior=fixed.RUNS/'t936_crowd'
    t.check_receipt(prior/'LOCAL_READBACK.json')
    a=read(prior/'audit/RESULT.json');assert a['state']=='AUDIT_PASS'
    source=base.DOC/'T936_CROWD_AUTHORIZATION.json'
    cfg=read(source);leases.verify_inputs(cfg)
    design=read(scene.DESIGN)
    keys=[f'A{i}_{mode}' for mode in ('source','scaled') for i in range(8)]
    cards={k:design['cards'][k] for k in keys}
    files=[HERE,PROTO,source,scene.ENTRY,scene.DESIGN,scene.SOURCES/'test_cases.py.txt',prior/'audit/RESULT.json',prior/'LOCAL_READBACK.json',Path(smt.__file__)]
    old={}
    for name in baseline:
        path=fixed.RUNS/name;t.check_receipt(path/'LOCAL_READBACK.json')
        files.extend([path/'LOCAL_READBACK.json',path/'CHECKED_RESULTS.json'])
        report=read(path/'CHECKED_RESULTS.json');assert not report['missing']
        old[name]={q['task']:q for q in report['rows'] if q['task'] in cards}
    for i,pair in enumerate(scene.decode()):assert cards[keys[i]]['original']==pair.tolist()
    for k in keys:
        for name in [baseline[0],baseline[2],baseline[4]]:
            if name!=baseline[0] and k.endswith('scaled'):continue
            files.append(fixed.ROOT/old[name][k]['trace'])
    pins=dict(cfg['inputs'])
    for path in files:
        key=base.pin(path)
        if key in pins:assert pins[key]==fixed.sha(path)
        pins[key]=fixed.sha(path)
    d=dict(inputs=pins,roles=ROLES,keys=keys,cards=cards,theta=cfg['theta'],maximum=sum(c['limit'] for c in cards.values()),upstream_pass=bool(a['upstream_pass'] and a['arrival']==4),actor=cfg['actor'],cpus=smt.topology())
    assert d['maximum']==613338
    leases.verify_inputs(d);guard();write(AUTH,d);OUT.mkdir();print('registered')
def prior_table(name):return {r['task']:r for r in read(fixed.RUNS/name/'CHECKED_RESULTS.json')['rows']}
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
                q=frozen.make(L,d['theta'])
                if probe:
                    for name in ([baseline[0]] if k.endswith('scaled') else [baseline[0],baseline[2],baseline[4]]):
                        with np.load(fixed.ROOT/prior_table(name)[k]['trace']) as prev:
                            assert np.array_equal(prev['initial'],s.initial) and np.array_equal(prev['states'][0],s.packet())
                            assert np.array_equal(prev['goal'],s.goal) and str(prev['scene'])==str(s.scene)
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
        if role=='verify':assert proofs==end('zero')
        return proofs
def audit(work,d):
    proof=end('verify');assert proof==end('zero')
    raw=end('measure');assert len(raw)==16
    total=0;rows={};tables={name:prior_table(name) for name in baseline}
    with ExitStack() as stack:
        L,_=l.bind(stack,work,14);sys.argv[1]='audit'
        for j,(k,row) in enumerate(zip(d['keys'],raw,strict=True)):
            guard();c=d['cards'][k];ep=OUT/'measure'/f'slot{j}'/k
            assert row==end(f'measure/slot{j}') and row['key']==k
            assert read(ep/'ATTEMPT.json')==dict(key=k,actor=d['actor'],limit=c['limit'])
            a,z=y.check_trace(ep,row,c,proof[k]['reset']);total+=len(a)
            assert np.array_equal(z['actions'][0],proof[k]['first']) and row['contacts']==z['contacts'].tolist()
            q=frozen.make(L,d['theta']);l.replay(q,L,z,guard)
            u,b=np.nonzero(z['hits']);pos=z['poses'][u]
            ang=pos[:,2]+policy.ANG[b]
            rays=pos[:,:2]+.48*np.c_[np.cos(pos[:,2]),np.sin(pos[:,2])]+6*z['states'][u,b,None]*np.c_[np.cos(ang),np.sin(ang)]
            centers=np.vstack([c['motion']['origin_xy'],a[:,7:]])[u*100]
            np.testing.assert_allclose(np.linalg.norm(rays-centers,axis=1),c['motion']['radius_m'],atol=5e-6,rtol=0)
            comp={name:tables[name][k]['author' if name in [baseline[1],baseline[3]] else 'outcome'] for name in baseline if k in tables[name]}
            rows[k]=dict(new=row['outcome'],steps=len(a),old=comp,active=int(np.any(np.array(q.extra)!=0,axis=1).sum()),seen=int(z['hits'].any(1).sum()),contacts=row['contacts'])
    counts={mode:{m:sum(k.endswith(mode) and v['new']==m for k,v in rows.items()) for m in ['arrival','collision','timeout','boundary']} for mode in ['source','scaled']}
    assert total<=d['maximum']
    return dict(state='AUDIT_PASS',physics=total,missing=0,rows=rows,counts=counts,upstream_pass=d['upstream_pass'])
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
