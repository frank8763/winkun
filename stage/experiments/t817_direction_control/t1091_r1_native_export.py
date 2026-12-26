"""One bounded Stage capture. No Actor, model checkpoint or optimizer is needed."""
from collections import deque
from contextlib import ExitStack,contextmanager
import inspect
import math
import os
from pathlib import Path
import sys
import time
import traceback
from unittest.mock import patch

import numpy as np
import t1091_r1_exporter as x
import t1091_r1_cold as cold

OUT=x.OUT
AUTH=OUT/'REGISTRATION.json'
LIVE=OUT/'native'


def source_pins():
    files=[OUT/'PROTOCOL.md',x.HERE/'t1091_r1_smoke.sh',x.ENV,x.STRICT,x.PLANT,x.V7/'phase10_stage1a_dense_env.py',x.V7/'stage8_full_plant_patch.py',
           x.V1/'assets/phase10_original_scene.mjb',x.V1/'assets/phase10_original_scene_state.npz',
           x.DOC/'T1091_MIN_REV1_PROTOCOL.md',x.DOC/'T1091_R1_NEXT_MINIMAL_DATA_CONTRACT.md',
           x.HERE/'t1091_r1_export_contract_validator.py',x.HERE/'t1091_r1_synthetic_export.py',
           x.HERE/'t1091_r1_cold.py',x.HERE/'t1091_r1_exporter.py',Path(__file__).resolve(),
           x.EX/'t786_ppo_retention_baseline/t786_native.py',x.EX/'retention_memory/resource_isolation.py',
           x.EX/'t761_shared_native_transfer/t761_geometry.py',x.EX/'retention_memory/frozen_native_setup.py',
           *[x.HERE/p for p in ['t915_pair.py','t917_learn.py','t899_mit.py','t945_surface.py','t947_range.py','t948_sensor.py']],
           *[x.ROOT/p['source'] for p in x.unit_map()['entries']],*(OUT/'synthetic').glob('*')]
    return {str(p.relative_to(x.ROOT)):x.sha(p) for p in sorted(set(files))}


@contextmanager
def native(work,guard,zero):
    # Bind the Stage copy even when a historical factory prepends a legacy Python search path.
    import types
    for name,path in [('training',x.V1.parent),('training.e2e_phase10_lidar_v1',x.V1),
                      ('training.e2e_phase10_lidar_v7_curriculum',x.V7)]:
        assert name not in sys.modules
        package=types.ModuleType(name)
        package.__path__=[str(path)]
        package.__package__=name
        package.__file__=str(path/"__init__.py")
        sys.modules[name]=package
        if '.' in name:
            setattr(sys.modules['training'],path.name,package)
    sys.path[:0]=[str(x.V1.parent.parent),str(x.V7)]
    import t917_learn as binder
    import t915_pair as panel
    import t948_sensor as surface
    with ExitStack() as stack:
        L,N=binder.bind(stack,work,14)
        binder.fixed.base.frozen_native_setup.install(None)
        import mujoco as mj
        if zero:
            for name in ['mj_step','mj_step1','mj_step2']:
                stack.enter_context(patch.object(mj,name,binder.base.core.forbid))
        with patch.object(L,'make_actor',lambda:None):
            N.start(6,time.time()+210)
        stack.callback(N.close)
        assert N.worker['actor'] is None
        from training.e2e_phase10_lidar_v7_curriculum import stage9_runtime_fullplant_fix_v5_2 as plant
        assert Path(plant.__file__).resolve()==x.PLANT,plant.__file__
        guard.check(True)
        yield N.worker,panel,surface,mj,plant


@contextmanager
def session(engine,folder,family,guard):
    worker,panel,surface,mj,plant=engine
    c=x.design()[family]
    h=np.zeros((1,5,5))
    h[0,:,:2]=c['origin']
    h[0,:,4]=c['radius']
    def check(*args,**kwargs):
        guard.check()
    with patch.object(panel.sc,'layout',lambda m,_:panel.layout(m,h)):
        s,_=panel.sc.opened(dict(cards=x.design()),family,worker,check,folder)
    try:
        e=s.env
        assert e.max_steps==s.cap==x.CAP and e.data.time==s.steps==e.step_count==0
        assert x.DT==e.model.opt.timestep and e.frame_skip==1
        ids=[e.id_lf_steer,e.id_rf_steer,e.id_lr_wheel,e.id_rr_wheel]
        joints=e.model.actuator_trnid[ids,0]
        assert all(e.model.jnt_type[j]==mj.mjtJoint.mjJNT_HINGE for j in joints)
        qa,va=e.model.jnt_qposadr[joints],e.model.jnt_dofadr[joints]
        limits=dict(wheel=float(e.max_wheel),steer=float(e.max_steer),
                    ctrl=e.model.actuator_ctrlrange[ids].tolist(),actuator_indices=list(map(int,ids)),
                    joint_qpos=qa.tolist(),joint_qvel=va.tolist(),dt=e.model.opt.timestep,
                    producer={name:str(Path(inspect.getsourcefile(getattr(e,name))).resolve().relative_to(x.ROOT))
                              for name in ('_policy_to_commands','_observation','_lidar48','_goal_state')})
        for a in [x.LOW,x.HIGH,[.36,-.57]]:
            v=np.asarray(a,dtype='f4')
            steer,wheel,*_=e._policy_to_commands(v)
            cold.same([wheel,steer],x.physical(v.tolist(),limits))
        yield s,limits
    finally:
        s.close()


def raw(s,mj,gs):
    e=s.env
    px,py,yaw,vx,vy,w=e._pose()
    stamp=float(e.data.time)
    origin=np.array([px+.48*math.cos(yaw),py+.48*math.sin(yaw),.36])
    gid=np.array([-1],dtype='i4')
    ranges=[]
    roles=[]
    for angle in np.linspace(-.75*math.pi,.75*math.pi,48,dtype='f4'):
        a=yaw+float(angle)
        d=mj.mj_ray(e.model,e.data,origin,np.array([math.cos(a),math.sin(a),0.]),np.ones(6,dtype='u1'),1,e.base_body_id,gid)
        ranges.append(6. if d<0 else min(d,6.))
        roles.append(gs.index(int(gid[0])) if 0<=d<6 and gid[0] in gs else -1)
    assert e.data.time==stamp and e.step_count==s.steps
    return dict(time=stamp,step=int(e.step_count),pose=[px,py,yaw],velocity=[vx,vy,w],prev=e.prev_action.tolist(),
                goal=e.goal_xy.tolist(),ray_m=ranges,role_ids=roles)


def frame(s,inner,limits):
    e=s.env
    d=e.data
    v=limits['joint_qvel']
    q=limits['joint_qpos']
    a=inner[-1]
    p=s.packet().copy()
    witness=s.w.get(e)
    cold.same(witness[2],[f['time'] for f in inner])
    cold.same(witness[0],[f['pose'] for f in inner])
    return dict(time=float(d.time),step=int(e.step_count),packet=p.tolist(),inner=list(inner),
        previous=s.previous.tolist(),previous_count=int(s.pn),mask=[r<6 for r in a['ray_m']],
        valid=[True]*48,role_ids=a['role_ids'],front_steer=[*d.qpos[q[:2]].tolist(),*d.qvel[v[:2]].tolist()],
        rear_qvel=d.qvel[v[2:]].tolist(),acceleration=d.qacc[:2].tolist(),qpos=d.qpos.tolist(),qvel=d.qvel.tolist())


def preview(folder,guard):
    folder.mkdir()
    out={}
    with native(folder,guard,True) as engine:
        worker,panel,surface,mj,plant=engine
        for family in x.design():
            sub=folder/family
            sub.mkdir()
            with session(engine,sub,family,guard) as (s,limits):
                gs=[s.env.model.geom(n).id for n in panel.NAMES]
                f=frame(s,[raw(s,mj,gs)]*4,limits)
                cold.packet(f)
                assert len(surface.prior.geometry_pairs(s.env))==78
                out[family]=dict(limits=limits,initial=x.digest(f),scene=s.scene,step=f['step'],clock=f['time'])
    x.write(folder/'RESULT.json',dict(status='PASS',reset=out,physics_steps=0,resources=guard.stats(),**x.BASE))
    print('PREVIEW PASS',next(iter(out.values())))


def capture(engine,folder,family,b,guard,ledger,unitsha,zero):
    worker,panel,surface,mj,plant=engine
    folder.mkdir()
    with session(engine,folder,family,guard) as (s,limits), ExitStack() as stack:
        e=s.env
        m=e.model
        gs=[m.geom(n).id for n in panel.NAMES]
        c=x.design()[family]
        xy=np.array(c['origin'])+np.arange(x.CAP+1)[:,None,None]*x.DT*np.array(c['velocity'])
        place=panel.fixture(m,gs,xy)
        pairs=surface.prior.geometry_pairs(e)
        scratch=mj.MjData(m)
        assert len(pairs)==78
        inner=deque([raw(s,mj,gs)]*4,maxlen=4)
        assert zero['initial']==x.digest(frame(s,inner,limits)) and zero['limits']==limits and zero['scene']==s.scene
        x.write(folder/'limits.json',limits)
        files={k:stack.enter_context((folder/(k+'.jsonl')).open('x')) for k in ['frames','pre','ticks','commands']}
        frames,pre,ticks=[],[],[]
        while s.steps<x.CAP:
            guard.check(True)
            k=s.steps//100
            f=frame(s,inner,limits)
            frames.append(f)
            x.line(files['frames'],f)
            a,key=x.draw(int(family[-2:]),b,k)
            if k>=5:
                r=x.freeze(family,b,frames[-6:],limits,unitsha)
                assert r['action_normalized']==a and r['decision_time_s']==e.data.time
                x.line(files['pre'],r)
                pre.append(r)
            u=np.array(a,dtype='f4')
            x.line(files['commands'],dict(step=s.steps,time=float(e.data.time),a=a,key=key))
            for j in range(100):
                guard.check()
                assert s.steps<x.CAP and ledger.tell()<10800
                place(s.steps+1)
                s.obs,_,s.term,s.trunc,s.info=s.native.step_checked(e,u)
                ledger.write(b'1')
                s.steps+=1
                step=int(e.step_count)
                assert step==s.steps and np.array_equal(e.data.geom_xpos[gs,:2],xy[step])
                rec=plant.get_last_step_record(e.data)
                assert rec['physics_calls']==1
                status=('collision' if s.info['collision'] else 'offroad' if max(abs(e.data.qpos[:2]))>7.5 else
                        'arrival' if s.info['reach_goal'] else 'timeout' if s.trunc else 'running')
                g=surface.snapshot(mj,m,scratch,pairs,e.data.qpos,False)
                contact=sorted(panel.base.ref.contacts(e,mj)) if s.info['collision'] else []
                gap=g[:2].tolist()
                for index,n in enumerate(panel.NAMES[:2]):
                    if n in contact:
                        gap[index]=0.
                q=dict(step=step,time=float(e.data.time),gap=gap,status=status,contact=contact,
                       flags=[bool(s.info['collision']),bool(s.info['reach_goal']),bool(s.trunc),bool(max(abs(e.data.qpos[:2]))>7.5)],
                       center=[rec['rear_mean'],rec['center_steer']],entered=rec['action_entering_dense_step'],
                       ctrl=e.data.ctrl[limits['actuator_indices']].tolist(),qpos=e.data.qpos.tolist(),surface=g.tolist())
                x.line(files['ticks'],q)
                ticks.append(q)
                if status!='running':
                    break
                if step%100 in (97,98,99,0):
                    inner.append(raw(s,mj,gs))
            s.previous=u
            s.pn=j+1
            if status!='running':
                break
        x.write(folder/'DONE.json',dict(steps=s.steps,status=status,decisions=len(frames),rows=len(pre),time=float(e.data.time)))
        print(family,b,s.steps,status,len(pre),flush=True)
        return [x.finish(r,ticks[r['physics_step_index']:],limits) for r in pre]


def run(mode,guard):
    syn=x.read(OUT/'synthetic/RESULT.json')
    assert syn['status']=='PASS' and len(syn['negative_tests'])==19 and not syn['physics_steps']
    if mode=='preview':
        assert not AUTH.exists() and not LIVE.exists()
        return preview(OUT/'zero_bound',guard)
    if mode=='register':
        assert not AUTH.exists() and not LIVE.exists() and x.read(OUT/'zero_bound/RESULT.json')['status']=='PASS'
        spec=dict(**x.BASE,**x.identity(),sources=source_pins(),zero_sha=x.sha(OUT/'zero_bound/RESULT.json'),
            cards=x.design(),max_episodes=12,max_physics=10800,wall_s=210,max_bytes=x.LIMIT,
            seed=x.SEED,low=x.LOW,high=x.HIGH,window_s=.6,hold=100,branches=4,prefix_decisions=5,
            d_max='nearest rank 95%, Euclidean LOO of unique complete TRAIN actions only. Flag any other exceeding this, do not tune.',
            split=x.SPLIT+'|family, SHA256 integer modulo 100, 60/15/10/15. No training or holdout use.',
            gate='Clock and units exact within 1e-10 and 3e-7 respectively, all actions verified per step, pre-label seal, no censored negative. Pilot only.')
        assert not any(v['split']=='HOLDOUT' for v in spec['cards'].values())
        x.write(AUTH,spec)
        print('REGISTERED',x.sha(AUTH))
        return
    assert mode=='capture' and not LIVE.exists()
    reg=x.read(AUTH)
    assert reg['sources']==source_pins() and reg['cards']==x.design() and reg['zero_sha']==x.sha(OUT/'zero_bound/RESULT.json')
    LIVE.mkdir()
    x.write(LIVE/'START.json',dict(**x.identity(),auth=x.sha(AUTH)))
    units=LIVE/'FIELD_UNIT_MAP.json'
    x.write(units,x.unit_map())
    rows=[]
    resets=x.read(OUT/'zero_bound/RESULT.json')['reset']
    with native(LIVE,guard,False) as engine,(LIVE/'steps.u8').open('xb',buffering=0) as ledger:
        for family in reg['cards']:
            for b in range(4):
                folder=LIVE/(family+f'-b{b}')
                rows.extend(capture(engine,folder,family,b,guard,ledger,x.sha(units),resets[family]))
        n=ledger.tell()
    x.bundle(LIVE,rows)
    assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<x.LIMIT
    x.write(LIVE/'RESULT.json',dict(status='CAPTURED_PENDING_AUDIT',steps=n,resources=guard.stats(),**x.BASE))
    print('CAPTURED',n,len(rows))


if __name__=='__main__':
    mode=sys.argv[1]
    with x.locked():
        try:
            run(mode,x.Guard())
        except BaseException:
            failure=OUT/(mode+'_failure_'+str(time.time_ns())+'.json')
            x.write(failure,dict(error=traceback.format_exc(),mode=mode,**x.identity(),**x.BASE))
            raise
