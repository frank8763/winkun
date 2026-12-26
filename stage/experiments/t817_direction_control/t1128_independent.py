"""Independent reconstruction from captured MJBs and raw prior receipts. No main-reader imports."""
import fcntl,hashlib,json,math,struct,traceback,gzip
from pathlib import Path
import numpy as np
import t1091_r1_exporter as x
O=x.RUNS/'t1128_factory'
A=x.RUNS/'t1109_fork'
H=x.RUNS/'t1124_two'
S=x.RUNS/'t1127_mirror'
M=x.V1/'assets/phase10_original_scene.mjb'
names=['left_front_steer_act','right_front_steer_act','left_rear_wheel_act','right_rear_wheel_act']
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for v in iter(lambda:f.read(262144),b''):h.update(v)
    return h.hexdigest()
def controls(m):
    ids=[m.actuator(k).id for k in names]
    assert ids==[0,1,2,3]
    joints=[m.joint(k.replace('_act','_joint')).id for k in names]
    assert [int(m.actuator_trnid[i,0]) for i in ids]==joints
    vals={'dt':float(m.opt.timestep),'joints':joints}
    for tag,field in [('ctrl','ctrlrange'),('ctrl_limited','ctrllimited'),('gain','gainprm'),('bias','biasprm'),
                      ('force','forcerange'),('force_limited','forcelimited'),('gear','gear')]:
        vals[tag]=[getattr(m,'actuator_'+field)[i].tolist() for i in ids]
    for tag,field in [('angle','range'),('joint_limited','limited'),('qa','qposadr'),('va','dofadr')]:
        vals[tag]=[getattr(m,'jnt_'+field)[i].tolist() for i in joints]
    return vals
def structural(m):
    post=[m.geom('real_circle_obs_%d'%i).id for i in range(5)]
    active=[];body=set()
    for i in range(m.ngeom):
        b=int(m.geom_bodyid[i])
        if b==0:continue
        masks=[bool((int(m.geom_contype[i])&int(m.geom_conaffinity[j]))|(int(m.geom_contype[j])&int(m.geom_conaffinity[i]))) for j in post]
        assert len(set(masks))==1
        if masks[0]:
            active.append(i)
            while b>0:body.add(b);b=int(m.body_parentid[b])
    assert len(active)==26
    joints=sorted(j for b in body for j in range(int(m.body_jntadr[b]),int(m.body_jntadr[b]+m.body_jntnum[b])))
    flat={}
    for idxes,key,fields in [(active+post,'geom','type bodyid contype conaffinity margin gap'),(active,'geom','pos size quat'),
           (sorted(body),'body','parentid pos quat jntadr jntnum'),(joints,'jnt','type bodyid pos axis qposadr dofadr')]:
        for f in fields.split():
            tag=key+'_'+f
            for i in idxes:
                val=np.atleast_1d(getattr(m,tag)[i]).tolist()
                if f=='quat' and val[max(range(4),key=lambda j:abs(val[j]))]<0:val=[-u for u in val]
                flat[tag+':'+str(i)]=val
    for j in joints:
        if int(m.jnt_type[j])==3:flat['hinge_zero:'+str(j)]=[float(m.qpos0[m.jnt_qposadr[j]])]
    identity=[active,sorted(body),joints,post,[m.geom(i).name for i in active+post],
              [m.body(i).name for i in sorted(body)],[m.joint(i).name for i in joints]]
    return active,post,identity,flat
def direction_test(m,ids,stored,g):
    import mujoco as mj
    dirs=[]
    for i in range(-4,5):
        for j in range(-4,5):
            for k in range(-4,5):
                if i==j==k==0:continue
                h=math.hypot(i,j,k);dirs.append((i/h,j/h,k/h))
    assert len(dirs)==728
    hi=0.;out=[]
    for row,i in enumerate(ids):
        g.check()
        rot=np.empty(9,dtype=np.float64)
        mj.mju_quat2Mat(rot,m.geom_quat[i])
        axes=rot.reshape((3,3)).T.tolist()
        xyz=m.geom_pos[i].tolist()
        a,b,c=m.geom_size[i].tolist()
        kind=int(m.geom_type[i])
        assert kind in (2,3,5,6)
        def dot(v,u):return math.fsum(t*w for t,w in zip(v,u))
        hits=[]
        for ix,v in enumerate(dirs):
            p,q,r=[abs(dot(ax,v)) for ax in axes]
            if kind==6:d=p*a+q*b+r*c
            elif kind==5:d=a*math.hypot(p,q)+b*r
            elif kind==3:d=a+r*b
            else:d=a
            hit=dot(xyz,v)+d
            hi=max(hi,abs(hit-stored[row,ix]))
            hits.append(hit)
        out.append(hits)
    return hi,out
def audit(g):
    import mujoco as mj
    t=x.read(O/'TRACE.json');reg=x.read(O/'REGISTRATION.json');plan=x.read(O/'COMPARE_PLAN.json')
    for auth in (reg,plan):
        for k,h in auth['pins'].items():
            g.check()
            assert sha(x.ROOT/k)==h,k
    assert t['events_sha']==sha(O/'events.jsonl') and t['reg_sha']==sha(O/'REGISTRATION.json')
    assert reg['name']==min(x.read(A/'REGISTRATION.json')['cards'])=='T1109-F0003-W0-V0'
    assert sha(O/'selected.mjb')==sha(O/'base.mjb')==reg['reference']==x.read(x.RUNS.parent/'t430_full_body_contact/audit.json')['current_model_sha256']
    assert len(t['selections'])==1 and t['selections'][0]['layout']=='reference' and t['selected_calls']==[dict(cls='Phase10Stage1ADenseEnv',file='reference.mjb')]
    assert all(sha(O/(p+'.mjb'))==r['sha'] for p,r in t['snapshots'].items())
    assert t['physics']==t['policy_calls']==0 and not t['blocked_calls'] and t['times']==[[0,0,0],[0,0,0]]
    old=x.RUNS.parent/'t444_paired_retention/geometry.mjb.gz'
    with gzip.open(old,'rb') as f:
        other=hashlib.sha256(f.read()).hexdigest()
    historical=other==sha(O/'patched.mjb')
    frame=x.read(O/'FRAME.json')
    digest=hashlib.sha256(json.dumps(frame,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    with (x.ROOT/reg['source_frame']).open() as f:original=json.loads(next(f))['frame']
    assert frame==original and frame['time']==frame['step']==0 and digest==t['zero_frame']
    counts={};lim=t['assembled']
    for root in (A,H):
        saved=x.read(root/'verify/RESULT.json')['cards']
        assert len(saved)==32 and sha(root/'zero/RESULT.json')==sha(root/'verify/RESULT.json')
        assert digest==saved[reg['name']]['initial'] and saved[reg['name']]['scene']==t['scene']
        counts[root.name]=sum(row['limits']==lim for row in saved.values())
        assert all(r['split']=='TRAIN' for r in x.read(root/'REGISTRATION.json')['cards'].values())
    load=[M,O/'base.mjb',O/'patched.mjb',O/'final.mjb']
    models=[mj.MjModel.from_binary_path(str(p)) for p in load]
    fields=list(map(controls,models))
    pre,base,mod,ready=fields
    assert mod==ready and pre['ctrl']==x.read(S/'LIMIT.json')['binary_ctrl']
    assert pre['ctrl'][:2]==[[-.45,.45]]*2 and pre['angle'][:2]==pre['ctrl'][:2]
    assert ready['ctrl']==base['ctrl']==lim['ctrl'] and ready['angle']==base['angle']
    assert ready['qa']==lim['joint_qpos'] and ready['va']==lim['joint_qvel']
    assert all(abs(abs(v)-math.pi/6)<1e-10 for item in ready['angle'][:2]+ready['ctrl'][:2] for v in item)
    events=[json.loads(line) for line in (O/'events.jsonl').read_text().splitlines()]
    assert len(events)==10 and [p['i'] for p in events]==list(range(10))
    assert [e['stage'] for e in events][:4]==['factory_expected','base_constructed','apply_static_fullplant:call','apply_static_fullplant:return']
    assert all(e['fields']==base for e in events[:3]) and all(e['fields']==ready for e in events[3:])
    assert len({e['owner'] for e in events[1:]})==1 and events[0]['owner']!=events[1]['owner']
    assert all(e['stage'].startswith('reset:') for e in events[4:8]) and events[-1]['stage']=='final_card' and events[-2]['stage']=='factory_reset_return'
    changed=sorted(k for k in base if base[k]!=ready[k])
    assert changed==['bias','gain']
    assert all(base['gain'][i][0]==-base['bias'][i][1]==6800 and ready['gain'][i][0]==-ready['bias'][i][1]==2400 for i in [0,1])
    assert all(ready['force'][i]==[-500,500] and ready['force_limited'][i] and ready['joint_limited'][i] for i in (0,1))
    assert all(ready['gain'][i][0]==-ready['bias'][i][2]==35 for i in [2,3])
    err=[];clips=[];targets=[]
    for ix,turn in enumerate([-.90,.90]):
        speed,u=struct.unpack('ff',struct.pack('ff',.76,turn))
        center=math.radians(25)*u
        drive=1.25*(speed+1)**2
        v=math.tan(center);z=.45*v
        vector=[math.atan(v/(1-z)),math.atan(v/(1+z)),drive*(1-2*z),drive*(1+2*z)]
        w=t['commands'][ix]
        assert w['a']==[speed,u]
        for check in (w['target'],w['unclipped'],x.read(S/'STATIC.json')['commands'][ix]['target']):
            err.extend(abs(u-v) for u,v in zip(vector,check))
        err.extend([abs(center-w['center'][1]),abs(drive-w['center'][0]),abs(drive-(vector[2]+vector[3])/2)])
        clips.append([not lo<=v<=hi for v,(lo,hi) in zip(vector,pre['ctrl'])])
        assert all(lo<=v<=hi for v,(lo,hi) in zip(vector,ready['ctrl']))
        targets.append(vector)
    assert clips==[[False,True,False,False],[True,False,False,False]] and max(err)<=1e-10
    arr=np.load(O/'SUPPORT.npy',allow_pickle=False)
    assert arr.shape==(4,26,728) and np.isfinite(arr).all()
    deltas=[];hi=[];structural_gap=[];flags=[]
    for ix,m in enumerate(models):
        ids,posts,identity,flat=structural(m)
        if ix==0:ref=flat;expected=identity
        same=identity==expected and set(flat)==set(ref)
        gap=max((max(abs(a-b) for a,b in zip(flat[k],ref[k])) for k in ref),default=0.) if same else None
        flags.append(same and gap<=1e-10);structural_gap.append(gap)
        e,vec=direction_test(m,ids,arr[ix],g)
        hi.append(float(e))
        if ix==0:origin=vec
        deltas.append(max(abs(u-v) for s,w in zip(vec,origin) for u,v in zip(s,w)))
    assert max(hi)<1e-10
    test=[*flags,all(d<=1e-10 for d in deltas),all(n==32 for n in counts.values())]
    # Cross-read the primary only after independently tabulating all controls and geometry.
    r=x.read(O/'RESULT.json')
    assert r['array_sha']==sha(O/'SUPPORT.npy') and r['plan_sha']==sha(O/'COMPARE_PLAN.json') and r['trace_sha']==sha(O/'TRACE.json')
    assert r['seen_reset_limits']==counts and sorted(r['patches_differ'])==changed and r['archived_T444_identical']==historical
    assert r['bare_clips']==clips and r['checks']['geometry']==all(flags)
    assert r['projections']==arr.size and max(abs(p-q) for p,q in zip(r['max_shape_delta'],deltas))<=1e-10
    assert (r['status']=='PASS_FACTORY_WITNESS')==all(test)
    for ix,label in enumerate(['bare','selected','patched','final']):
        assert r['model_sha'][label]==sha(load[ix])
        info=r['layout_and_dynamics'][label]
        assert info['gain']==[v[0] for v in fields[ix]['gain']] and info['ctrl']==fields[ix]['ctrl']
        assert info['joint_range']==fields[ix]['angle'] and info['force']==fields[ix]['force']
        assert info['post_sizes']==[models[ix].geom(j).size.tolist() for j in posts]
        assert info['post_positions']==[models[ix].geom(j).pos.tolist() for j in posts]
    out=dict(status='PASS_INDEPENDENT_AUDIT',witness='PASS' if all(test) else 'FAIL',fields_changed=changed,reset_contracts=counts,
        max_structural_errors=structural_gap,vehicle_tree_identical=flags,archived_T444_bytes_match=historical,
        raw_events=len(events),raw_models=4,projection_count=int(arr.size),directional_delta=deltas,max_projection_error=max(hi),
        commands=targets,command_max_error=max(err),negative_control_clips=clips,placement='reference binary prior to static patch',
        result_sha=sha(O/'RESULT.json'),trace_sha=sha(O/'TRACE.json'),physics=0,policy_calls=0,resources=g.stats(),**x.identity(),**x.BASE)
    x.write(O/'INDEPENDENT.json',out)
    print(out)
if __name__=='__main__':
    with x.locked(),(x.RUNS.parent/'.stage_native_exclusive.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        g=x.Guard()
        x.write(O/'AUDIT_START.json',dict(result_sha=sha(O/'RESULT.json'),**x.identity()))
        try:audit(g)
        except BaseException:
            x.write(O/'FAILED_AUDIT.json',dict(trace=traceback.format_exc(),**x.identity(),**x.BASE))
            raise
