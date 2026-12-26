"""Read-only admission comparison on T1128 captured models and previous reset contracts."""
import os,sys,json,fcntl,traceback,itertools,hashlib,gzip
from pathlib import Path
import numpy as np
import t1091_r1_exporter as x
O=x.RUNS/'t1128_factory'
T=x.RUNS/'t1127_mirror'
A=O/'COMPARE_PLAN.json'
J=x.RUNS.parent/'t444_paired_retention'
M=x.V1/'assets/phase10_original_scene.mjb'
LAYERS=['bare','selected','patched','final']
def rel(p):return str(p.relative_to(x.ROOT))
def verify(p,g):
    for k,h in x.read(p)['pins'].items():
        g.check()
        assert (x.ROOT/k).resolve().is_relative_to(x.ROOT) and x.sha(x.ROOT/k)==h,k
def plan(g):
    verify(O/'REGISTRATION.json',g)
    t=x.read(O/'TRACE.json')
    assert t['reg_sha']==x.sha(O/'REGISTRATION.json') and t['events_sha']==x.sha(O/'events.jsonl') and t['frame_sha']==x.sha(O/'FRAME.json')
    p=Path('/proc',str(t['pid']),'stat')
    assert not p.exists() or int(p.read_text().rsplit(')',1)[1].split()[19])!=t['ticks']
    files=[f for f in O.rglob('*') if f.is_file()]
    assert len(list(O.glob('*.mjb')))==4 and not list(O.glob('*FAIL*'))
    for k,v in t['snapshots'].items():assert x.sha(O/(k+'.mjb'))==v['sha']
    files.extend([x.HERE/f for f in ['t1128_compare.py','t1128_independent.py','t1098_fit.py','t1098_data.py','t1093_gpu.py']])
    old=x.EX/'t445_minimal_retention/protocol.json'
    files.extend([old,J/'geometry.mjb.gz',J/'geometry_encoding_receipt.json'])
    for p in files[-2:]:assert x.sha(p)==x.read(old)['inputs'][str(p)]
    assert x.read(old)['geometry_original_sha256']==x.read(files[-1])['original_sha256']
    x.write(A,dict(pins={rel(p):x.sha(p) for p in files},layers=LAYERS,scope='no further native session or forward calls',
      historical_patch='T444 is post-trace provenance only, no role in preset gate',directions=728,parts=26,
      resources=g.stats(),**x.identity(),**x.BASE))
def inspect(m):
    posts=[int(m.geom('real_circle_obs_'+str(j)).id) for j in range(5)]
    def parts(j):
        return [i for i in range(m.ngeom) if m.geom_bodyid[i] and
                ((m.geom_contype[i]&m.geom_conaffinity[j]) or (m.geom_conaffinity[i]&m.geom_contype[j]))]
    ids=parts(posts[0])
    assert len(ids)==26 and all(parts(j)==ids for j in posts)
    bs=set()
    for i in ids:
        b=int(m.geom_bodyid[i])
        while b:
            bs.add(b);b=int(m.body_parentid[b])
    bodies=sorted(bs)
    joints=[i for i in range(m.njnt) if m.jnt_bodyid[i] in bs]
    data=dict(parts=ids,bodies=bodies,joints=joints,posts=posts,
              names=[m.geom(i).name for i in ids+posts]+[m.body(i).name for i in bodies]+[m.joint(i).name for i in joints])
    for idx,fields in [(ids+posts,'geom_type geom_bodyid geom_contype geom_conaffinity geom_margin geom_gap'),
                       (ids,'geom_pos geom_size geom_quat'),(bodies,'body_parentid body_pos body_quat body_jntadr body_jntnum'),
                       (joints,'jnt_type jnt_bodyid jnt_pos jnt_axis jnt_qposadr jnt_dofadr')]:
        for k in fields.split():data[k]=getattr(m,k)[idx].tolist()
    data['hinge_zero']=[float(m.qpos0[m.jnt_qposadr[j]]) for j in joints if m.jnt_type[j]==3]
    z=dict(post_positions=m.geom_pos[posts].tolist(),post_sizes=m.geom_size[posts].tolist(),timestep=m.opt.timestep,
           gain=m.actuator_gainprm[:4,0].tolist(),force=m.actuator_forcerange[:4].tolist(),ctrl=m.actuator_ctrlrange[:4].tolist(),
           joint_range=m.jnt_range[m.actuator_trnid[:4,0]].tolist(),condim=m.geom_condim[ids+posts].tolist(),
           friction=m.geom_friction[ids+posts].tolist(),damping=m.dof_damping.tolist(),armature=m.dof_armature.tolist(),
           cone=int(m.opt.cone),noslip=int(m.opt.noslip_iterations))
    return data,z
def diff(a,b):
    mismatch={}
    for k,v in a.items():
        if v==b[k]:continue
        if k=='names' or np.shape(v)!=np.shape(b[k]):mismatch[k]='different';continue
        left=np.array(v);right=np.array(b[k])
        d=np.abs(left-right)
        if k.endswith('_quat'):d=np.minimum(d.max(1),np.abs(left+right).max(1))
        if d.max()>1e-10:mismatch[k]=float(d.max())
    return mismatch
def supports(models,geom,g):
    from t1098_fit import Device
    dev=Device(g)
    t=dev.t
    dirs=np.array([u for u in itertools.product(range(-4,5),repeat=3) if any(u)],dtype=float)
    assert dirs.shape==(728,3)
    u=dev.tensor(dirs);u=u/t.linalg.vector_norm(u,dim=1,keepdim=True)
    result=[]
    with t.inference_mode():
        for m,z in zip(models,geom):
            dev.check()
            ids=z['parts']
            pos=dev.tensor(m.geom_pos[ids])
            quat=dev.tensor(m.geom_quat[ids])
            s=dev.tensor(m.geom_size[ids])
            kind=dev.tensor(m.geom_type[ids])
            assert set(kind.tolist())<={2,3,5,6}
            v=u.expand(26,-1,3)
            # R(q)^T u using the conjugate rotation.
            w=quat[:,0,None,None]
            q=-quat[:,None,1:].expand_as(v)
            tmp=2*t.linalg.cross(q,v)
            local=v+w*tmp+t.linalg.cross(q,tmp)
            dot=(pos[:,None,:]*v).sum(2)
            radial=t.linalg.vector_norm(local[:,:,:2],dim=2)
            axial=t.abs(local[:,:,2])
            h=t.where(kind[:,None]==6,(local.abs()*s[:,None,:]).sum(2),
              t.where(kind[:,None]==5,s[:,0,None]*radial+s[:,1,None]*axial,
              s[:,0,None]+(kind[:,None]==3)*s[:,1,None]*axial))
            result.append((dot+h).cpu().numpy())
    arr=np.stack(result)
    assert arr.shape==(4,26,728) and np.isfinite(arr).all()
    with (O/'SUPPORT.npy').open('xb') as f:np.save(f,arr,allow_pickle=False)
    return np.max(np.abs(arr-arr[0]),axis=(1,2)).tolist(),dev.summary()
def evaluate(g):
    verify(A,g);verify(O/'REGISTRATION.json',g)
    import mujoco as mj
    reg=x.read(O/'REGISTRATION.json');t=x.read(O/'TRACE.json')
    events=[json.loads(a) for a in (O/'events.jsonl').read_text().splitlines()]
    paths=[M]+[O/(k+'.mjb') for k in LAYERS[1:]]
    models=[mj.MjModel.from_binary_path(str(p)) for p in paths]
    data,dyn=map(list,zip(*(inspect(m) for m in models)))
    delta={k:diff(data[0],g0) for k,g0 in zip(LAYERS,data)}
    support,resource=supports(models,data,g)
    names=[ev['stage'] for ev in events]
    trace=(len(events)==t['events']==10 and names[:4]==['factory_expected','base_constructed','apply_static_fullplant:call','apply_static_fullplant:return']
         and names[-2:]==['factory_reset_return','final_card'] and len({ev['owner'] for ev in events[1:]})==1)
    lim=t['assembled'];a=x.read(T/'STATIC.json')
    layers=[x.sha(p) for p in paths]
    expected=(layers[1]==x.sha(O/'base.mjb')==reg['reference'] and len(t['selected_calls'])==len(t['selections'])==1 and t['selections'][0]['chosen']=='reference.mjb')
    limits=all(v['fields']['ctrl']==lim['ctrl'] and v['fields']['angle']==dyn[1]['joint_range'] for v in events)
    patch_consistency=all(v['fields']==t['snapshots']['selected' if v['i']<3 else 'patched']['fields'] for v in events)
    assembly=all(z['ctrl']==lim['ctrl'] for z in dyn[1:]) and dyn[0]['ctrl']==x.read(T/'LIMIT.json')['binary_ctrl'] and dyn[0]['ctrl']!=lim['ctrl']
    saved={}
    for folder in ('t1109_fork','t1124_two'):
        zero=x.read(x.RUNS/folder/'zero/RESULT.json')['cards']
        saved[folder]=sum(z['limits']==lim for z in zero.values())
    with (x.ROOT/reg['source_frame']).open() as f:frame=json.loads(f.readline())['frame']
    identical=(frame==x.read(O/'FRAME.json') and x.digest(frame)==t['zero_reference']==t['zero_frame'] and t['scene']==t['scene_reference'])
    cmds=t['commands'];tol=1e-10;err=[];bare_clipped=[]
    for c,b in zip(cmds,a['commands']):
        center=x.physical(c['a'],lim)
        raw,v,cut=x.transform(center,lim)
        for q,z in [(center,c['center']),(raw,c['unclipped']),(v,c['target']),(v,b['target'])]:err.extend(abs(i-j) for i,j in zip(q,z))
        assert not any(cut)
        bare_clipped.append(x.transform(center,dict(lim,ctrl=dyn[0]['ctrl']))[2])
    l,r=[c['target'] for c in cmds]
    err.extend(abs(i-j) for i,j in zip(l,[-r[1],-r[0],r[3],r[2]]))
    err.extend(abs(sum(z['target'][2:])/2-z['center'][0]) for z in cmds)
    passed=dict(trace=trace,reference=expected,limits=limits,assembly=assembly,patch=patch_consistency,observed_zeros=all(n==32 for n in saved.values()),
           frame=identical,zero_steps=t['times']==[[0,0,0],[0,0,0]] and not t['blocked_calls'],geometry=not any(delta.values()),
           support=max(support)<=tol,commands=max(err)<=tol,bare_negative=bare_clipped==[[False,True,False,False],[True,False,False,False]])
    old=gzip.decompress((J/'geometry.mjb.gz').read_bytes())
    archived=hashlib.sha256(old).hexdigest()==x.read(J/'geometry_encoding_receipt.json')['original_sha256']
    assert archived
    result=dict(status='PASS_FACTORY_WITNESS' if all(passed.values()) else 'FAIL_FACTORY_WITNESS',
       checks=passed,assembly_order=names,model_sha=dict(zip(LAYERS,layers)),seen_reset_limits=saved,
       patches_differ=[k for k,v in events[2]['fields'].items() if v!=events[3]['fields'][k]],
       archived_T444_identical=old==(O/'patched.mjb').read_bytes(),geometry_differences=delta,layout_and_dynamics=dict(zip(LAYERS,dyn)),
       command_max_error=max(err),bare_clips=bare_clipped,max_shape_delta=support,projections=4*26*728,
       trace_sha=x.sha(O/'TRACE.json'),array_sha=x.sha(O/'SUPPORT.npy'),plan_sha=x.sha(A),resources=resource,
       physics=0,policy_calls=0,**x.identity(),**x.BASE)
    x.write(O/'RESULT.json',result)
    print({k:v for k,v in result.items() if k!='layout_and_dynamics'})
if __name__=='__main__':
    with x.locked(),(x.RUNS.parent/'.stage_native_exclusive.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        g=x.Guard();mode=sys.argv[1];assert mode in ('plan','compare')
        if mode=='plan':assert not A.exists()
        else:x.write(O/'COMPARE_START.json',dict(plan_sha=x.sha(A),**x.identity()))
        try:
            if mode=='plan':plan(g)
            else:
                with (x.RUNS.parent/'.stage_gpu.lock').open('rb') as p,(x.RUNS/'.stage_gpu.lock').open('rb') as q:
                    for file in (p,q):fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    evaluate(g)
        except BaseException:
            x.write(O/('FAILED_'+mode+'.json'),dict(trace=traceback.format_exc(),**x.identity(),**x.BASE))
            raise
