"""T1129: zero-time original and reflected Stage resets. All integrations prohibited."""
import os,sys,fcntl,traceback,json,hashlib,gzip,subprocess
from contextlib import ExitStack
from unittest.mock import patch
from pathlib import Path
import numpy as np
import t1091_r1_exporter as x
import t1128_guard as guard
O=x.RUNS/'t1129_entry'
T=x.RUNS/'t1127_mirror'
U=x.RUNS/'t1128_factory'
F=x.RUNS/'t1109_fork'
REG=O/'REGISTRATION.json'
P=x.DOC/'T1129_ENTRY_PROTOCOL.md'
def rel(p):return str(p.relative_to(x.ROOT))
def retired(row):
    p=Path('/proc',str(row['pid']),'stat')
    assert not p.exists() or int(p.read_text().rsplit(')',1)[1].split()[19])!=row['ticks']
def active(g):
    g.check(True)
    assert not (O/'STOP').exists()
    assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running','--no-legend'],text=True).strip()
def verify(plan,g):
    z=x.read(plan)
    for k,h in z['pins'].items():
        g.check()
        p=x.ROOT/k
        assert p.resolve().is_relative_to(x.ROOT) and x.sha(p)==h,k
    retired(z)
    return z
def register(g):
    assert x.sha(P)=='404f6c09b80df0480e83e47c597ef96d5a32be8d7566ac6103af91d9282af54d'
    assert os.environ['STAGE_RUN_ROOT']==str(x.RUNS.parent)
    assert b'T1128 ' in (x.ROOT/'stage/docs/RESEARCH_STATUS.md').read_bytes()[:64]
    pins={}
    for folder in (T,U):
        a=x.read(folder/'LOCAL_READBACK.json')
        assert x.sha(folder/'SHA256.txt')==a['sha256_list']
        for h,k in (s.split('  ',1) for s in (folder/'RECEIPT.sha256').read_text().splitlines()):
            assert x.sha(x.ROOT/k)==h
        for h,k in (s.split('  ',1) for s in (folder/'SHA256.txt').read_text().splitlines()):
            if k in pins:assert pins[k]==h
            pins[k]=h
    old=a['retired']+[[a['pid'],a['ticks']]]
    for pid,t in old:retired(dict(pid=pid,ticks=t))
    for cpu in [*range(8,16),*range(24,32)]:
        assert Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list').read_text().strip()==f'{cpu%16},{cpu%16+16}'
    assert a['witness']=='FAIL_FACTORY_WITNESS' and a['supplementary_audit']=='PASS_INDEPENDENT_BITSET_AND_LOADER_AUDIT'
    assert a['negative_controls_rejected']==4 and x.read(T/'INDEPENDENT.json')['support_gate']=='PASS'
    static=x.read(T/'STATIC.json')
    assert static['status']=='FAIL_STATIC' and all(static['pairs'].values()) and all(k['static_pass'] for k in static['cards'].values())
    assert not x.read(T/'INDEPENDENT.json')['joint_families']
    cards={k:v['card'] for k,v in static['cards'].items()}
    frames=x.read(T/'STATIC_PLAN.json')['frames']
    f=x.read(F/'REGISTRATION.json')
    assert len(frames)==32 and len(cards)==64 and all(cards[k+'_O']==v for k,v in f['cards'].items())
    families=x.read(F/'split_manifest.json')['TRAIN']
    assert len(families)==8 and sorted({c['layout'] for c in cards.values()})==families
    assert all(c['split']==x.partition(c['layout'])=='TRAIN' for c in cards.values())
    assert f['actor_sha']=='851888b5d0ea558f09f7575a4ce032de5c8906a3a9170e8e45e8725a0826dbd9'
    files=[x.ROOT/k for k in x.read(U/'REGISTRATION.json')['pins'] if k.endswith(('.py','.npz','.sh','.mjb'))]
    files+=[T/n for n in ('STATIC.json','STATIC_PLAN.json','STATIC_INDEPENDENT.json','INDEPENDENT.json','RESULT.json','REGISTRATION.json')]
    files+=[U/n for n in ('REGISTRATION.json','TRACE.json','patched.mjb','ASSEMBLY_CONTRACT.json','RESULT.json','INDEPENDENT.json','MASKS.json','MASKS_INDEPENDENT.json')]
    files+=[F/n for n in ('REGISTRATION.json','FIELD_UNIT_MAP.json','split_manifest.json','verify/RESULT.json','zero/RESULT.json')]
    files+=[x.HERE/n for n in ('t1128_guard.py','t1123_entry.py','t1123_independent.py','t1093_gpu.py','t1098_fit.py','t1098_data.py','t1096_geometry_audit.py','t1091_r1_export_contract_validator.py')]
    files+=[x.DOC/n for n in ('T1127_MIRROR_PROTOCOL.md','T1128_FACTORY_REPORT.md','T1128_MASK_NOTE.md','T1109_FORK_PROTOCOL.md')]
    files+=[x.ROOT/k for k in frames.values()]
    files+=[x.RUNS.parent/'t444_paired_retention/geometry.mjb.gz']
    for p in files:
        g.check()
        assert pins[rel(p)]==x.sha(p),p
    files.extend([P,Path(__file__).resolve(),x.DOC/'T895_OPEN_SIDE_DESIGN.json',x.RUNS/'memory_weighted_fork/training_geometry_inventory/main_result.json'])
    files.extend(d/k for d in (T,U) for k in ('SHA256.txt','LOCAL_READBACK.json','RECEIPT.sha256'))
    assert not list(O.iterdir())
    x.write(REG,dict(pins={rel(p):x.sha(p) for p in files},cards=cards,families=families,frames=frames,
        prior_retired=old,actions=[[.76,-.90],[.76,.90]],model=guard.PATCH,actor=f['actor_sha'],
        split='seen TRAIN only',radius=.0618029965255788,cap=dict(assembly=64,commands=128,geometry=8320,steps=0,
        per_stage_s=210,bytes=32*2**20,rays=39936,old_rows=224,static_audit=64),resources=g.stats(),**x.identity(),**x.BASE))
def capture(g,attempts):
    reg=verify(REG,g)
    import mujoco as mj
    import t1091_r1_native_export as n
    from t1095_gate_v2 import native
    from t947_range import measure
    import t1123_entry as scheduling
    work=O/'native';work.mkdir()
    zero=x.read(F/'zero/RESULT.json')['cards']
    contract=x.read(U/'ASSEMBLY_CONTRACT.json')
    assert len(contract)==54
    baseline=(U/'patched.mjb').read_bytes()
    guard.validate_bytes(baseline)
    archived=(x.RUNS.parent/'t444_paired_retention/geometry.mjb.gz').read_bytes()
    assert hashlib.sha256(archived).hexdigest()==guard.ARCHIVE and gzip.decompress(archived)==baseline
    def refuse(*a,**kw):raise RuntimeError('T1129 zero-time only')
    def watch(frame,kind,value):
        if kind!='return' or frame.f_code.co_name!='apply_static_fullplant':return
        env=frame.f_locals.get('env')
        if not hasattr(env,'model'):return
        m=env.model
        buf=np.zeros(mj.mj_sizeModel(m),dtype=np.uint8)
        mj.mj_saveModel(m,None,buf)
        assembled.append(guard.validate_bytes(buf.tobytes()))
        assert len(assembled)==1 and buf.tobytes()==baseline
    cards=reg['cards']
    stream=O/'NATIVE.jsonl'
    with ExitStack() as stack:
        for fn in ('mj_step','mj_step1','mj_step2'):stack.enter_context(patch.object(mj,fn,refuse))
        engine=stack.enter_context(native(work,g,True,14))
        worker,panel,_,_,plant=engine
        assert worker['actor'] is None
        for fn in ('mj_step','mj_step1','mj_step2'):stack.enter_context(patch.object(mj,fn,refuse))
        stack.enter_context(patch.object(plant,'_REAL_MJ_STEP',refuse))
        stack.enter_context(patch.object(x,'CAP',1800))
        stack.enter_context(patch.object(x,'design',lambda:cards))
        dst=stack.enter_context(stream.open('x'))
        for tag,c in sorted(cards.items()):
            g.check(True)
            assert len(attempts)<reg['cap']['assembly'] and not (O/'STOP').exists()
            attempts.append(tag); sub=work/tag;sub.mkdir()
            assembled=[]
            with ExitStack() as one:
                assert sys.getprofile() is None
                sys.setprofile(watch)
                try:s,lim=one.enter_context(n.session(engine,sub,tag,g))
                finally:sys.setprofile(None)
                assert assembled==[reg['model']]
                e=s.env;m=e.model;d=e.data
                config=guard.require_assembly(m,contract)
                assert guard.require_card(m,c)
                posts=[m.geom(k).id for k in panel.NAMES]
                parts=[i for i in range(m.ngeom) if m.geom_bodyid[i] and (m.geom_contype[i]&m.geom_conaffinity[posts[0]] or m.geom_contype[posts[0]]&m.geom_conaffinity[i])]
                assert len(parts)==26 and len(posts)==5
                z=n.frame(s,[n.raw(s,mj,posts)]*4,lim)
                ref=zero[tag[:-2]]
                assert lim==ref['limits'] and z['time']==z['step']==0
                if tag.endswith('_O'):assert x.digest(z)==ref['initial'] and s.scene==ref['scene']
                hits=set()
                for contact in d.contact:
                    i,j=int(contact.geom1),int(contact.geom2)
                    hits.update(((i,j),(j,i)))
                geom=[]
                for j in posts:
                    vals=[1000.*float(measure(mj,m,d,i,j,hits,True)['gap']) for i in parts]
                    assert np.isfinite(vals).all()
                    geom.append(dict(gaps_mm=vals,contacts=[i for i in parts if (i,j) in hits],min_mm=min(vals)))
                start=d.ctrl.copy();cmds=[]
                for a in reg['actions']:
                    u=np.asarray(a,dtype='f4')
                    theta,mean,*_=e._policy_to_commands(u)
                    raw=[*plant.ackermann(theta),*plant.rear_differential(theta,mean)]
                    scratch=mj.MjData(m);scratch.ctrl[:4]=[theta,theta,mean,mean]
                    ctx=dict(physics_calls=0)
                    plant._apply_runtime_fullplant(m,scratch,ctx)
                    assert scratch.time==0 and ctx['physics_calls']==1
                    cmds.append(dict(a=u.tolist(),center=[mean,theta],raw=raw,target=scratch.ctrl[:4].tolist()))
                assert np.array_equal(start,d.ctrl) and d.time==s.steps==e.step_count==0 and worker['actor'] is None
                row=dict(tag=tag,frame=z,initial=x.digest(z),scene=s.scene,assembly=assembled[0],config=config,
                      settings=guard.settings(m),world_pos=m.geom_pos[:22].tolist(),world_size=m.geom_size[:22].tolist(),limits=lim,
                      geometry=geom,parts=parts,posts=posts,commands=cmds,clock=scheduling.schedule(c))
                x.line(dst,row)
                assert dst.tell()<12*2**20
    assert len(attempts)==len(set(attempts))==64
    x.write(O/'CAPTURE.json',dict(status='COMPLETE_ZERO_ONLY',reg_sha=x.sha(REG),stream_sha=x.sha(stream),cards=len(attempts),
          commands=2*len(attempts),geometry=130*len(attempts),physics=0,policy_calls=0,resources=g.stats(),**x.identity(),**x.BASE))
    print('sealed 64 original and reflected reset witnesses',stream.stat().st_size)
def pin(g,mode):
    verify(REG,g)
    files=[REG,O/'START.json',O/'CAPTURE.json',O/'NATIVE.jsonl']
    a=x.read(O/'CAPTURE.json')
    assert a['stream_sha']==x.sha(O/'NATIVE.jsonl') and a['reg_sha']==x.sha(REG)
    retired(a)
    files.extend(p for p in (O/'native').rglob('*') if p.is_file())
    if mode=='analyze':
        files.append(x.HERE/'t1129_observe.py')
    else:
        verify(O/'ANALYZE_PLAN.json',g)
        r=x.read(O/'RESULT.json');retired(r)
        assert r['plan_sha']==x.sha(O/'ANALYZE_PLAN.json')
        files.extend([O/'ANALYZE_PLAN.json',O/'ANALYZE_START.json',O/'RESULT.json',O/'RAYS.npz',x.HERE/'t1129_independent.py'])
    x.write(O/(mode.upper()+'_PLAN.json'),dict(pins={rel(p):x.sha(p) for p in files},reg_sha=x.sha(REG),resources=g.stats(),**x.identity(),**x.BASE))
if __name__=='__main__':
    mode=sys.argv[1]
    assert mode in ('register','capture','analyze','audit')
    with x.locked(),(x.RUNS.parent/'.stage_native_exclusive.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        g=x.Guard();active(g);attempts=[]
        if mode=='register':O.mkdir()
        elif mode=='capture':x.write(O/'START.json',dict(reg_sha=x.sha(REG),**x.identity()))
        else:assert not (O/(mode.upper()+'_PLAN.json')).exists()
        try:
            if mode=='register':register(g)
            elif mode=='capture':capture(g,attempts)
            else:pin(g,mode)
        except BaseException:
            x.write(O/('FAILED_'+mode+'.json'),dict(trace=traceback.format_exc(),attempts=attempts,**x.identity(),**x.BASE))
            raise
