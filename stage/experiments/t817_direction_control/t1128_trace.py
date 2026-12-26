"""Trace the one-shot Stage assembly, without action, Actor or integration."""
import sys,os,hashlib,fcntl,json,traceback,subprocess
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
import t1091_r1_exporter as x
O=x.RUNS/'t1128_factory'
P=x.DOC/'T1128_FACTORY_PROTOCOL.md'
T=x.RUNS/'t1127_mirror'
F=x.RUNS/'t1109_fork'
H=x.RUNS/'t1124_two'
J=x.RUNS.parent/'t430_full_body_contact'
LEG=x.ROOT/'stage/legacy/stage_daad_g4h_multibranch_night_v1/runner'
REG=O/'REGISTRATION.json'
REF='5faeeb1db0d212f97f855f4e17e9f33e6f9cdcdcfce80281674dfa87ee76ad76'
NAME='T1109-F0003-W0-V0'
def rel(p):return str(p.relative_to(x.ROOT))
def check(g):
    assert not (O/'STOP').exists()
    assert os.sched_getaffinity(0)=={14}
    g.check(True)
def register(g):
    assert x.sha(P)=='380568681ee5ad9fa59549e6df44e6de6a4b48d9c47199b17ef61f5b4b7ecb7b'
    assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running','--no-legend'],text=True).strip()
    assert os.environ['STAGE_RUN_ROOT']==str(x.RUNS.parent)
    parent=x.read(T/'LOCAL_READBACK.json')
    assert x.sha(T/'SHA256.txt')==parent['sha256_list'] and parent['static']=='FAIL_LIMIT_MISMATCH'
    assert all(x.sha(x.ROOT/k)==h for h,k in (line.split('  ',1) for line in (T/'RECEIPT.sha256').read_text().splitlines()))
    retired=parent['retired']+[[parent['pid'],parent['ticks']]]
    for pid,t in retired:
        p=Path('/proc',str(pid),'stat')
        assert not p.exists() or int(p.read_text().rsplit(')',1)[1].split()[19])!=t
    for k in [*range(8,16),*range(24,32)]:
        assert Path(f'/sys/devices/system/cpu/cpu{k}/topology/thread_siblings_list').read_text().strip()==f'{k%16},{k%16+16}'
    old={k:h for h,k in (line.split('  ',1) for line in (T/'SHA256.txt').read_text().splitlines())}
    frames=x.read(T/'STATIC_PLAN.json')['frames']
    files=[x.ROOT/frames[NAME],x.DOC/'T1127_MIRROR_REPORT.md',x.DOC/'T1127_MIRROR_PROTOCOL.md',x.DOC/'T1127_LIMIT_NOTE.md']
    files.extend(T/p for p in ['REGISTRATION.json','RESULT.json','INDEPENDENT.json','STATIC_PLAN.json','STATIC.json','STATIC_INDEPENDENT.json','LIMIT.json','LIMIT_INDEPENDENT.json'])
    for folder in [F,H]:
        files.extend(folder/v for v in ['REGISTRATION.json','verify/RESULT.json','zero/RESULT.json'])
    for p in files:assert old[rel(p)]==x.sha(p),p
    assert x.read(T/'INDEPENDENT.json')['support_gate']=='PASS' and x.read(T/'STATIC_INDEPENDENT.json')['entry']=='FAIL'
    assert x.read(T/'LIMIT_INDEPENDENT.json')['status']=='PASS_LIMIT_RECONSTRUCTION'
    jfiles={d['path']:d['sha256'] for d in x.read(J/'local_manifest.json')['files']}
    for f in (J/'audit.json',J/'protocol.json'):
        assert jfiles[rel(f)]==x.sha(f)
        files.append(f)
    assert x.read(J/'audit.json')['current_model_sha256']==x.read(J/'protocol.json')['model_sha256']==REF
    assert x.read(J/'audit.json')['state']=='PASS'
    for k,h in x.read(F/'REGISTRATION.json')['sources'].items():
        if k.endswith(('.py','.sh','.mjb','.npz')):
            p=x.ROOT/k
            assert p.resolve().is_relative_to(x.ROOT) and x.sha(p)==h,k
            files.append(p)
    files+=[P,Path(__file__).resolve(),LEG/'native_factory_utils.py',x.V7/'stage8_full_plant_patch.py',x.HERE/'t889_resume.py',
            x.EX/'night_20261130_1201/stage1130_resources.py',T/'SHA256.txt',T/'RECEIPT.sha256',T/'LOCAL_READBACK.json',F/'split_manifest.json']
    cards=x.read(F/'REGISTRATION.json')['cards']
    assert NAME==min(cards) and len(cards)==32 and cards==x.read(H/'REGISTRATION.json')['cards']
    assert all(c['split']==x.partition(c['layout'])=='TRAIN' for c in cards.values())
    assert x.read(F/'split_manifest.json')['TRAIN']==sorted(set(c['layout'] for c in cards.values()))
    for f in (F,H):assert x.sha(f/'zero/RESULT.json')==x.sha(f/'verify/RESULT.json')==x.read(f/'REGISTRATION.json')['zero']
    x.write(REG,dict(pins={rel(p):x.sha(p) for p in files},name=NAME,prior_retired=retired,reference=REF,
           source_frame=frames[NAME],actions=[[.76,-.9],[.76,.9]],seen_only=True,roles=['trace','compare','audit','seal'],
           cap=dict(seconds_each=210,bytes=64*2**20,assembly=1,snapshots=4,events=32,directions=728,integrations=0),
           resources=g.stats(),**x.identity(),**x.BASE))
def observed(m):
    ids=[0,1,2,3];k=m.actuator_trnid[ids,0]
    return dict(ctrl=m.actuator_ctrlrange[ids].tolist(),ctrl_limited=m.actuator_ctrllimited[ids].tolist(),
        joints=k.tolist(),angle=m.jnt_range[k].tolist(),joint_limited=m.jnt_limited[k].tolist(),
        qa=m.jnt_qposadr[k].tolist(),va=m.jnt_dofadr[k].tolist(),gain=m.actuator_gainprm[ids].tolist(),
        bias=m.actuator_biasprm[ids].tolist(),force=m.actuator_forcerange[ids].tolist(),
        force_limited=m.actuator_forcelimited[ids].tolist(),gear=m.actuator_gear[ids].tolist(),dt=float(m.opt.timestep))
def trace(g,log):
    r=x.read(REG)
    for k,h in r['pins'].items():assert x.sha(x.ROOT/k)==h,k
    work=O/'native';work.mkdir()
    import mujoco as mj
    import t1091_r1_native_export as n
    from t1095_gate_v2 import native
    card=x.read(F/'REGISTRATION.json')['cards'][NAME]
    zero=x.read(F/'zero/RESULT.json')['cards'][NAME]
    models={};prov=[];calls=[];blocked=[]
    def forbid(*args,**kwargs):
        blocked.append('attempt')
        raise RuntimeError('T1128 forbids integration and policy execution')
    def snap(tag,m):
        if tag in models:return
        assert len(models)<4
        size=mj.mj_sizeModel(m)
        assert size<=12*2**20
        buf=np.zeros(size,dtype=np.uint8)
        mj.mj_saveModel(m,None,buf)
        p=O/(tag+'.mjb')
        with p.open('xb') as f:f.write(buf.tobytes())
        models[tag]=dict(size=size,sha=x.sha(p),fields=observed(m))
    def event(tag,m,seq=None):
        assert len(log)<32
        row=dict(i=len(log),stage=tag,fields=observed(m),owner=int(id(m)))
        if seq is not None:row['snapshot']=seq
        log.append(row)
        with (O/'events.jsonl').open('a') as f:x.line(f,row)
        if seq:snap(seq,m)
    def monitor(frame,ev,arg):
        if ev not in ('call','return'):return
        co=frame.f_code
        if co.co_name not in ('__init__','apply_static_fullplant','_apply_static_full_plant','reset','create','isolated_constructor','counted','opened','step','patched_step'):return
        file=co.co_filename.rsplit('/',1)[-1]
        fn=co.co_name
        if fn=='isolated_constructor' and file=='native_factory_utils.py' and ev=='call':
            a=frame.f_locals
            ptr=frame.f_back
            for j in range(12):
                if ptr is None:break
                if ptr.f_code.co_name=='create' and 'expected' in ptr.f_locals and isinstance(ptr.f_locals['expected'],mj.MjModel):
                    u=ptr.f_locals
                    prov.append(dict(layout=str(u.get('layout')),chosen=Path(a['selected_mjb']).name,
                                     factory=ptr.f_code.co_filename.rsplit('/',1)[-1],base=Path(a['module'].__file__).name,
                                     selector=file,expected_reference_sha=REF))
                    event('factory_expected',u['expected'],'selected')
                    break
                ptr=ptr.f_back
        if file=='<stage_g2d_isolated_base_constructor>' and fn=='__init__' and ev=='return':
            obj=frame.f_locals.get('self')
            if hasattr(obj,'model'):event('base_constructed',obj.model,'base')
        if fn in ('apply_static_fullplant','_apply_static_full_plant') and file in ('stage9_runtime_fullplant_fix_v5_2.py','stage8_full_plant_patch.py'):
            obj=frame.f_locals.get('env')
            if hasattr(obj,'model'):event(fn+':'+ev,obj.model,'patched' if fn=='apply_static_fullplant' and ev=='return' else None)
        if fn=='reset' and file in ('phase10_scene_e2e_env.py','phase10_stage1a_dense_env.py','phase10_strict_mujoco_env.py','train_stage3_full_indoor_auto.py'):
            obj=frame.f_locals.get('self')
            if hasattr(obj,'model'):event('reset:'+file+':'+ev,obj.model)
        if fn=='create' and file=='native_env.py' and ev=='return' and isinstance(arg,tuple) and hasattr(arg[0],'model'):
            event('factory_reset_return',arg[0].model)
            calls.extend(frame.f_locals.get('events',[]))
        if fn in ('step','patched_step') and file in ('stage9_runtime_fullplant_fix_v5_2.py','phase10_stage1a_dense_env.py') and ev=='call':forbid()
    with ExitStack() as stack:
        for method in ('mj_step','mj_step1','mj_step2'):stack.enter_context(patch.object(mj,method,forbid))
        engine=stack.enter_context(native(work,g,True,14))
        worker,panel,_,_,plant=engine
        assert worker['actor'] is None
        for method in ('mj_step','mj_step1','mj_step2'):stack.enter_context(patch.object(mj,method,forbid))
        stack.enter_context(patch.object(plant,'_REAL_MJ_STEP',forbid))
        stack.enter_context(patch.object(x,'design',lambda:{NAME:card}))
        stack.enter_context(patch.object(x,'CAP',1800))
        sub=work/NAME;sub.mkdir()
        check(g)
        assert sys.getprofile() is None
        sys.setprofile(monitor)
        try:s,lim=stack.enter_context(n.session(engine,sub,NAME,g))
        finally:sys.setprofile(None)
        e=s.env
        check(g)
        event('final_card',e.model,'final')
        gs=[e.model.geom(z).id for z in panel.NAMES]
        frame=n.frame(s,[n.raw(s,mj,gs)]*4,lim)
        x.write(O/'FRAME.json',frame)
        start=[float(e.data.time),s.steps,e.step_count]
        cmds=[]
        for a in r['actions']:
            inp=np.array(a,dtype='f4')
            steer,mean,*_=e._policy_to_commands(inp)
            raw=[*plant.ackermann(steer),*plant.rear_differential(steer,mean)]
            scratch=mj.MjData(e.model)
            scratch.ctrl[:4]=[steer,steer,mean,mean]
            ctx=dict(physics_calls=0)
            plant._apply_runtime_fullplant(e.model,scratch,ctx)
            assert scratch.time==0
            cmds.append(dict(a=inp.tolist(),center=[mean,steer],unclipped=raw,target=scratch.ctrl[:4].tolist(),counter_is_conversion_only=ctx['physics_calls']))
        end=[float(e.data.time),s.steps,e.step_count]
        assert not blocked and start==end==[0,0,0] and worker['actor'] is None
        fields=dict(assembled=lim,zero_frame=x.digest(frame),zero_reference=zero['initial'],scene=s.scene,scene_reference=zero['scene'],
            same_limits=zero['limits']==lim,commands=cmds,times=[start,end],engine=mj.__version__,
            installed_scale=plant.STAGE17_E1E_REAR_DIFF_GAP_SCALE,selected_calls=[dict(file=Path(v['selected_mjb']).name,cls=v['name']) for v in calls],
            selections=prov,events=len(log),snapshots=models,entrypoints_blocked=True,blocked_calls=blocked)
    check(g)
    assert len(log)<=32 and len(models)<=4
    x.write(O/'TRACE.json',dict(**fields,reg_sha=x.sha(REG),events_sha=x.sha(O/'events.jsonl'),frame_sha=x.sha(O/'FRAME.json'),
           physics=0,policy_calls=0,resources=g.stats(),**x.identity(),**x.BASE))
    print('trace',list(models),prov,[v['stage'] for v in log],fields['same_limits'],fields['scene']==zero['scene'],x.digest(frame)==zero['initial'])
    print({k:v['sha'] for k,v in models.items()})
if __name__=='__main__':
    mode=sys.argv[1]
    with x.locked(),(x.RUNS.parent/'.stage_native_exclusive.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        g=x.Guard();log=[]
        assert mode in ('register','trace')
        if mode=='register':O.mkdir()
        else:
            assert REG.is_file()
            x.write(O/'START.json',dict(reg_sha=x.sha(REG),**x.identity()))
        try:
            if mode=='register':register(g)
            else:trace(g,log)
        except BaseException:
            x.write(O/('FAILED_'+mode+'.json'),dict(events=len(log),trace=traceback.format_exc(),**x.identity(),**x.BASE))
            raise
