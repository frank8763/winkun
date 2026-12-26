"""Zero integration. Check the actual Stage collision geometry and archived sensor failures."""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import fcntl, sys, os, time, signal, shutil
import numpy as np
import t945_clear as old
import t946_geometry as geo
from t945_clear import fixed, base, leases, guard, pilot, smt, t, read, write, l, end
HERE=Path(__file__).resolve()
OUT=pilot.OUT=fixed.RUNS/'t946_calibration'
AUTH=pilot.AUTH=base.DOC/'T946_CALIBRATION_AUTHORIZATION.json'
PROTO=base.DOC/'T946_CALIBRATION_PROTOCOL.md'
MJB=fixed.ROOT/'stage/runtime/mk-mini/training/e2e_phase10_lidar_v1/assets/phase10_original_scene.mjb'
LAST=old.OUT/'LOCAL_READBACK_FINAL.json'
LEVELS=[.05,.12,.20,0.,-.003]
RADII=[.26,.238,.219]
LIMIT=16*2**20
def resource():
    guard()
    cpus=smt.topology()
    free,overlap=leases.resource_sample()
    assert 14 in free and os.sched_getaffinity(0)=={14}
    return dict(reserved=cpus,physical_free=sorted(free),overlap=overlap,cpu=14,
                free_disk=shutil.disk_usage(fixed.ROOT).free)
def register():
    assert not OUT.exists() and not AUTH.exists()
    t.check_receipt(LAST)
    prior=read(old.AUTH)
    assert read(old.OUT/'audit_recovery/RESULT.json')['state']=='AUDIT_PASS'
    starts=[read(f) for f in sorted(old.OUT.rglob('START.json'))]
    assert all(fixed.base.service.startticks(r['pid'])!=r['ticks'] for r in starts)
    files=[HERE,PROTO,Path(geo.__file__),old.HERE,old.AUTH,MJB,LAST,base.ref.GEOMETRY,
           Path(old.surface.__file__),Path(smt.__file__),Path(leases.__file__),Path(pilot.__file__)]
    pins={base.pin(f):fixed.sha(f) for f in files}
    pins.update({m['path']:m['sha256'] for m in read(LAST)['members'] if '/train/' in m['path'] and
                 m['path'].endswith(('DONE.json','surface.npz','physics.f64'))})
    assert sum(a.endswith('surface.npz') for a in pins)==96
    leases.verify_inputs(prior)
    design=dict(inputs=pins,levels=LEVELS,radii=RADII,tolerance=.002,controls=80,stress_max=96,
                physics=0,actor=0,optimizer=0,output_bytes=LIMIT,wall_per_role=300,roles=['main','audit','close'],
                resource=resource(),previous_exited=starts,global_panel=False)
    leases.verify_inputs(design)
    write(AUTH,design);OUT.mkdir()
    print('REGISTERED',len(pins),fixed.sha(AUTH))
def model(mj):
    m=mj.MjModel.from_binary_path(str(MJB));m.opt.timestep=.002
    assert m.nq==20 and m.ngeom==53 and mj.__version__=='3.9.0'
    return m,mj.MjData(m)
def bodies(m):
    ids=[i for i in range(m.ngeom) if m.geom_bodyid[i] and
         (m.geom_contype[i]&m.geom_conaffinity[11] or m.geom_contype[11]&m.geom_conaffinity[i])]
    assert len(ids)==26 and m.geom(23).name=='chassis_collision'
    return ids
def contacts(d):
    return {pair for v in d.contact for pair in [(int(v.geom1),int(v.geom2)),(int(v.geom2),int(v.geom1))]}
def controls(mj,cold):
    from t761_geometry import refit_world
    m,d=model(mj)
    ids=bodies(m)
    # Preserve the compiler's boxes for walls (translation only).
    leaves={int(m.bvh_nodeid[n]):n for n in range(int(m.body_bvhnum[0])) if (m.bvh_child[n]==-1).all()}
    def setpos(j,pos):
        m.geom_pos[j]=pos
        m.bvh_aabb[leaves[j],:3]=pos
    for j in range(1,22):setpos(j,[20.+j*5,40.,.25])
    for j,r in enumerate(RADII,11):m.geom_size[j,:2]=r,.25
    cases=[(j,axis,sign,g) for j in [11,12,13,1] for axis in [0,1] for sign in [-1,1] for g in LEVELS]
    out={}
    for j,axis,sign,g in (reversed(cases) if cold else cases):
        guard()
        if j==1 and axis==1:j=3
        i=23 if axis==0 else (25 if sign==1 else 27)
        half=m.geom_size[j,axis] if j<11 else m.geom_size[j,0]
        center=np.array([0.,0.,.25])
        center[1-axis]=0. if axis==0 else .30
        center[axis]=sign*((.43 if axis==0 else .305)+half+g)
        setpos(j,center);refit_world(m,[11,12,13])
        mj.mj_forward(m,d)
        assert d.time==0 and np.array_equal(d.qpos,m.qpos0) and np.array_equal(d.geom_xpos[j],center)
        # Recompute the expected offset from this specific face, in world coordinates.
        edge=d.geom_xpos[i,axis]+sign*(m.geom_size[i,0] if axis==0 else m.geom_size[i,1])
        ref=abs(center[axis]-edge)-half
        assert abs(ref-g)<1.e-10 and abs(d.geom_xpos[i,1-axis]-center[1-axis])<1.e-10
        hit=contacts(d)
        allrows={k:geo.measure(mj,m,d,k,j,hit,cold) for k in ids}
        raw=allrows[i]['raw'];gap=min(v['gap'] for v in allrows.values())
        active=sorted(k for k in ids if (k,j) in hit)
        err=max(abs(raw-g),abs(gap-g))
        sign_ok=(not active and min(raw,gap)>0 if g>0 else
                 i in active and max(raw,gap)<0 if g<0 else True)
        name=f'{j}_{axis}_{sign}_{g}'
        out[name]=dict(obstacle=j,part=i,center=center.tolist(),expect=g,raw_target=raw,calibrated=gap,
                    raw_min=min(v['raw'] for v in allrows.values()),contact=active,error=err,
                    passed=bool(err<=.002 and sign_ok),certificates={str(k):v for k,v in allrows.items() if v['proof']})
        setpos(j,[20.+j*5,40.,.25])
    assert len(out)==80
    return out

def stress(mj,cold):
    from t761_geometry import refit_world
    m,d=model(mj)
    cards=read(old.AUTH)['cards']
    h,_=old.tracks(cards[sorted(cards)[0]])
    old.p.layout(m,h)
    ids=[m.geom(n).id for n in old.p.NAMES]
    episodes=sorted((old.OUT/'train').glob('slot*/*/surface.npz'))
    assert len(episodes)==96
    rows={}
    for f in (reversed(episodes) if cold else episodes):
        guard()
        saved=read(f.parent/'DONE.json')
        card=cards[saved['key']]
        key=str(f.parent.relative_to(old.OUT/'train'))
        with np.load(f,allow_pickle=False) as z:
            idx=np.argwhere(z['gaps'][:-1]==0)
            if not len(idx):
                rows[key]=None
                continue
            a,b=idx[0];k=int(z['frames'][a]);i,j=map(int,z['pairs'][b])
            d.qpos[:]=z['qpos'][a]
        assert i in bodies(m) and j in ids[:3] and 0<k<saved['steps']
        if cold:
            ph=np.memmap(f.parent/'physics.f64',mode='r',dtype='<f8',shape=(saved['steps'],17))
            assert np.array_equal(ph[k-1,:2],d.qpos[:2]) and not ph[k-1,3]
            m.geom_pos[ids,:2]=ph[k-1,7:].reshape(5,2)
            refit_world(m,ids)
        else:
            _,centers=old.tracks(card)
            old.p.fixture(m,ids,centers)(k)
        mj.mj_forward(m,d)
        assert d.time==0.
        hit=contacts(d)
        r=geo.measure(mj,m,d,i,j,hit,cold)
        rows[key]=dict(**r,step=k,part=i,person=j,contact=(i,j) in hit,
                       passed=r['raw']==0. and (i,j) not in hit and r['proof'] is not None)
    return rows
def evaluate(cold):
    sys.path.insert(0,str(base.ref.GEOMETRY.parent))
    import mujoco as mj
    with ExitStack() as stack:
        for name in ('mj_step','mj_step1','mj_step2'):
            stack.enter_context(patch.object(mj,name,base.core.forbid))
        a=controls(mj,cold);b=stress(mj,cold)
    present=[v for v in b.values() if v is not None]
    counts=dict(controls=len(a),passed=sum(v['passed'] for v in a.values()),max_error_m=max(v['error'] for v in a.values()),
                training_screened=len(b),zero_pairs=len(present),false_zero_gt_2mm=sum(v['gap']>.002 for v in present),
                false_zero_gt_5cm=sum(v['gap']>.05 for v in present),missing=0,physics=0,actor=0,optimizer=0)
    ok=counts['passed']==80 and bool(present) and all(v['passed'] for v in present)
    if cold:
        src=end('main')
        assert a==src['controls'] and b==src['stress'] and counts==src['counts'] and ok==src['qualified']
        return dict(state='AUDIT_PASS',qualified=ok,counts=counts,resource=resource(),main_sha=fixed.sha(OUT/'main/RESULT.json'))
    return dict(state='COMPLETE',qualified=ok,counts=counts,controls=a,stress=b,resource=resource())
def run(role):
    resource()
    if role=='prepare':return register()
    design=read(AUTH);leases.verify_inputs(design)
    assert role in design['roles']
    if role=='close':
        audit=end('audit')
        assert audit['state']=='AUDIT_PASS' and audit['main_sha']==fixed.sha(OUT/'main/RESULT.json')
        files=[HERE,PROTO,AUTH,Path(geo.__file__),*sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in files)<LIMIT-100000
        t.receipt(files,OUT/'LOCAL_READBACK.json')
        print('READBACK',len(files),audit['qualified']);return
    if role=='audit':end('main')
    data=l.record(OUT/role,lambda:evaluate(role=='audit'))
    print(role,data['qualified'],data['counts'])
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    def alarm(*args):raise TimeoutError('role limit')
    signal.signal(signal.SIGALRM,alarm);signal.alarm(300)
    with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(sys.argv[1])
