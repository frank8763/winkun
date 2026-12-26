"""Post hoc T1127. Test limit provenance against archived setpoints and joint angles."""
import sys,gzip,json,itertools,traceback
import numpy as np
import t1091_r1_exporter as x
O=x.RUNS/'t1127_mirror'
PLAN=O/'LIMIT_PLAN.json'
M=x.V1/'assets/phase10_original_scene.mjb'
def rel(p):return str(p.relative_to(x.ROOT))
def plan(g):
    note=x.DOC/'T1127_LIMIT_NOTE.md'
    assert x.sha(note)=='d395c72fc3c5c05fd0d86856eb2d56f5a0b9e7b64707e6c68a888e9cb9e3214e'
    assert x.read(O/'STATIC_INDEPENDENT.json')['entry']=='FAIL' and x.read(O/'STATIC.json')['status']=='FAIL_STATIC'
    assert x.read(O/'STATIC_INDEPENDENT.json')['static_sha']==x.sha(O/'STATIC.json')
    assert x.sha(M)==x.read(O/'STATIC_PLAN.json')['pins'][rel(M)]
    s=x.RUNS/'t1126_prefix'
    assert x.sha(s/'SHA256.txt')==x.read(s/'LOCAL_READBACK.json')['sha256_list']
    hashes={k:h for h,k in (line.split('  ',1) for line in (s/'SHA256.txt').read_text().splitlines())}
    files=[note,M,O/'STATIC.json',O/'STATIC_INDEPENDENT.json',O/'STATIC_PLAN.json',x.HERE/'t1127_limits.py',
           x.HERE/'t1127_limits_independent.py',x.HERE/'t1091_r1_cold.py',x.HERE/'t1091_r1_exporter.py',
           x.HERE/'t1091_r1_native_export.py',x.HERE/'t1109_fork.py',x.HERE/'t1124_two.py',x.PLANT,x.ENV,x.STRICT,
           x.ROOT/'stage/docs/day_20261206/memory_weighted_fork/front_steering_geometry_contract/FINDINGS.md']
    cases={}
    for tag,folder,k in [('L','t1109_fork',101),('H','t1124_two',401)]:
        f=x.RUNS/folder
        raw=[f/a for a in ['zero/RESULT.json','verify/RESULT.json','REGISTRATION.json','cold/RESULT.json']]
        assert x.read(f/'cold/RESULT.json')['status']=='PASS'
        assert x.sha(raw[0])==x.sha(raw[1])==x.read(raw[2])['zero']
        for i,n in enumerate(sorted(x.read(O/'STATIC_PLAN.json')['frames'])):
            g.check()
            p=f/'physical'/f'slot{i%16}'/(n+'-B0')/'ticks.jsonl.gz'
            raw.append(p)
            cases[tag+'_'+n]=dict(name=n,first=k,path=rel(p),zero=rel(raw[0]))
        for p in raw:assert hashes[rel(p)]==x.sha(p),p
        files.extend(raw)
    assert len(cases)==64
    x.write(PLAN,dict(cases=cases,pins={rel(f):x.sha(f) for f in files},max_read=38400,max_window=22400,physics=0,
             max_seconds=210,scope='post hoc read-only, no gate change',resources=g.stats(),**x.identity(),**x.BASE))
def main(g):
    import mujoco
    reg=x.read(PLAN)
    for k,h in reg['pins'].items():assert x.sha(x.ROOT/k)==h
    z=x.read(O/'STATIC.json')
    m=mujoco.MjModel.from_binary_path(str(M))
    lim=z['limits'];ids=lim['actuator_indices'];jj=m.actuator_trnid[ids,0]
    assert m.jnt_qposadr[jj].tolist()==lim['joint_qpos']
    raw=m.actuator_ctrlrange[ids]
    assert abs(float(np.abs(raw-lim['ctrl']).max())-z['max_limit_error'])<=1e-10
    assert m.actuator_ctrllimited[ids].all()
    acts=np.array([[.76,-.90],[.76,.90]],dtype=np.float32).astype(float)
    versions=[]
    for a in acts:
        p=x.physical(a.tolist(),lim)
        pre,cmd,clip=x.transform(p,lim)
        bare=np.clip(pre,*raw.T)
        versions.append(dict(native=cmd,binary=bare.tolist(),delta=(np.array(cmd)-bare).tolist(),unclipped=pre))
    rows={}
    for name,c in reg['cases'].items():
        g.check()
        assert x.read(x.ROOT/c['zero'])['cards'][c['name']]['limits']==lim
        with gzip.open(x.ROOT/c['path'],'rt') as f:
            records=[json.loads(line) for line in itertools.islice(f,600)]
        assert len(records)==600
        assert all(r['step']==i and abs(r['time']-i/500)<=1e-10 for i,r in enumerate(records,1))
        sub=records[c['first']-1:]
        assert all(r['entered']==acts[0].tolist() for r in sub)
        ctrl=np.asarray([r['ctrl'] for r in sub])
        q=np.asarray([r['qpos'] for r in sub])[:,lim['joint_qpos'][:2]]
        assert np.isfinite(ctrl).all() and np.isfinite(q).all()
        ok={k:int((np.abs(ctrl-versions[0][k]).max(axis=1)<=1e-10).sum()) for k in ['native','binary']}
        hit=np.flatnonzero((q[:,1]<raw[1,0])|(q[:,1]>raw[1,1]))
        rows[name]=dict(n=len(sub),matches=ok,beyond=len(hit),first=int(hit[0]+1) if len(hit) else None,
           final_rad=q[-1].tolist(),end_error_rad=(q[-1]-ctrl[-1,:2]).tolist(),max_abs_actual_rf=float(np.abs(q[:,1]).max()),
           worst_native_error=float(np.abs(ctrl-versions[0]['native']).max()))
    assert sum(r['n'] for r in rows.values())==22400
    x.write(O/'LIMIT.json',dict(rows=rows,versions=versions,binary_ctrl=raw.tolist(),binary_steer_joint=m.jnt_range[jj[:2]].tolist(),
           native_ctrl=lim['ctrl'],plan_sha=x.sha(PLAN),steps_read=38400,window_steps=22400,physics=0,
           resources=g.stats(),**x.identity(),**x.BASE))
    print(raw,versions)
if __name__=='__main__':
    with x.locked():
        g=x.Guard();mode=sys.argv[1]
        assert mode in ('plan','read')
        if mode=='plan':assert not PLAN.exists()
        else:x.write(O/'LIMIT_START.json',dict(plan_sha=x.sha(PLAN),**x.identity()))
        try:(plan if mode=='plan' else main)(g)
        except BaseException:
            x.write(O/('FAILED_LIMIT_'+mode+'.json'),dict(trace=traceback.format_exc(),**x.identity(),**x.BASE))
            raise
