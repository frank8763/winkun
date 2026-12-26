"""Shared I/O and resource isolation only. No scientific geometry or event routines."""
from contextlib import ExitStack
from pathlib import Path
import fcntl,subprocess,sys,traceback,time
import t1091_r1_exporter as x
R,D,E=x.RUNS,x.DOC,x.HERE
O=R/'t1135_velocity'
G=R/'t1134_projection'
L=R/'t1133_history'
B=R/'t1132_pose_error_recovery'
T=R/'t1131_clearance'
H=R/'t1130_turn'
A=R/'t1128_factory/ASSEMBLY_CONTRACT.json'
STATUS=x.ROOT/'stage/docs/RESEARCH_STATUS.md'
REG=O/'REGISTRATION.json'
BASE=dict(actor_gate='NO-GO',physics=0,static_forward=0,policy_queries=0,**x.BASE)
def rel(p):return str(p.relative_to(x.ROOT))
def retired(d):
    q=Path('/proc',str(d['pid']),'stat')
    assert not q.exists() or int(q.read_text().rsplit(')',1)[1].split()[19])!=d['ticks']
def check(g):
    g.check()
    assert not (O/'STOP').exists() and not list(O.glob('*FAIL*')) and not list(D.glob('T1135_FAIL*'))
def verify(pins,g):
    for k,h in pins.items():
        check(g)
        p=x.ROOT/k
        assert p.resolve().is_relative_to(x.ROOT) and x.sha(p)==h,k
def register(g,stack):
    assert not list(R.glob('t1135*')) and not list(D.glob('T1135_FAIL*'))
    assert x.sha(G/'RECEIPT.sha256')=='189fb9df8c7a8b0bdb385579357c82f2c544cf036f148046419c629cf250f33b'
    assert x.sha(STATUS)==x.read(G/'LOCAL_READBACK.json')['status_after']=='d3e1e9aba05d355470e7b6c0e3f1c0d97fa59c7f35e74d25894e16f1991e90ed'
    for j in range(8,16):
        assert Path(f'/sys/devices/system/cpu/cpu{j}/topology/thread_siblings_list').read_text().strip()==f'{j},{j+16}'
    ledgers=[];files=set();exit_count=0
    for root in [G,L,B,T,H]:
        subprocess.run(['sha256sum','-c','--quiet',str(root/'RECEIPT.sha256')],cwd=x.ROOT,check=True)
        record=x.read(root/'LOCAL_READBACK.json')
        retired(record)
        for pid,ticks in record['retired']:retired(dict(pid=pid,ticks=ticks))
        exit_count+=1+len(record['retired'])
        files.update(root/n for n in ['LOCAL_READBACK.json','SHA256.txt','RECEIPT.sha256'])
        ledgers.append({s[66:]:s[:64] for s in (root/'SHA256.txt').read_text().splitlines()})
    assert x.read(B/'LOCAL_READBACK.json')['read_span_deviation']
    assert x.read(L/'INDEPENDENT.json')['gates']['direction']==False
    assert x.read(L/'IMPACT_INDEPENDENT.json')['status']=='PASS_RECONSTRUCTION'
    assert x.read(T/'INDEPENDENT.json')['status']=='PASS_RECONSTRUCTION'
    assert x.read(H/'cold/RESULT.json')['status']=='PASS'
    cards=x.read(H/'REGISTRATION.json')['cards']
    paths=x.read(B/'REGISTRATION.json')['tracks']
    assert len(paths)==len(set(paths.values()))==192 and paths==x.read(T/'REGISTRATION.json')['paths']
    assert len(cards)==64 and len({a['layout'] for a in cards.values()})==8
    assert all(x.partition(a['layout'])==a['split']=='TRAIN' for a in cards.values())
    assert set(paths)=={k+':'+h for k in cards for h in 'NLR'}
    decisions=x.read(L/'REGISTRATION.json')['paths']
    assert decisions==x.read(T/'WHEEL_PLAN.json')['paths']==x.read(B/'REGISTRATION.json')['decisions']
    assert paths==x.read(G/'REGISTRATION.json')['tracks']
    for key,q in paths.items():
        assert len({ledgers[j][q] for j in [0,2,3,4]})==1
        alt=decisions[key]
        assert len({ledgers[j][alt] for j in [1,2,3,4]})==1
        assert Path(q).with_name('decisions.jsonl')==Path(alt) and q.endswith('/ticks.jsonl.gz')
        files.update([x.ROOT/q,x.ROOT/alt])
    assert x.read(G/'INDEPENDENT.json')['gates']['F']==dict(first=True,ticks=True)
    assert x.read(G/'SCALE_INDEPENDENT.json')['dominant']==19
    assert x.read(T/'WHEEL_INDEPENDENT.json')['rows']==x.sha(T/'WHEEL_CASES.json')
    for name in ['t1130_turn','t1109_fork','t1111_early']:
        f=R/name/'FIELD_UNIT_MAP.json';files.add(f);units=x.read(f)['entries']
        from t1091_r1_cold import check_units
        assert len(units)==120 and check_units(x.read(f)).shape==(2,120)
        for i,(field,unit,scale) in enumerate([('body_vx','m/s',1),('body_vy','m/s',1),('base_qvel_5','rad/s',2),('planar_speed','m/s',1)],53):
            t=units[i]
            assert (t['channel_index'],t['name'],t['unit'],t['physical_per_stored'])==(i,field,unit,scale)
            assert t['is_input'] and not t['is_label'] and t['valid_range']==([0,2] if i==56 else [-2,2])
    for folder,names in [(G,'REGISTRATION CASES RESULT INDEPENDENT SCALE SCALE_INDEPENDENT FIGURE FIGURE_PLAN T1134_FAIL_1797602966652701812'),
                        (L,'REGISTRATION INDEPENDENT'),(B,'REGISTRATION CASES INDEPENDENT'),(T,'REGISTRATION CASES INDEPENDENT WHEEL_CASES WHEEL_PLAN WHEEL_INDEPENDENT'),
                        (H,'REGISTRATION cold/RESULT analysis/CASES analysis/INDEPENDENT')]:
        files.update(folder/(s+'.json') for s in names.split())
    files.update([A,G/'STEPS.npy',x.ENV,E.parent/'retention_memory/resource_isolation.py',
                  E.parent/'night_20261130_1201/stage1130_resources.py'])
    files.update(D/(k+'.md') for k in 'T1091_MIN_REV1_PROTOCOL T1113_ACTOR_DECISION T1130_TURN_REPORT T1131_CLEARANCE_REPORT T1131_WHEEL_NOTE T1132_POSE_ERROR_REPORT T1133_HISTORY_REPORT T1134_PROJECTION_REPORT T1134_PROJECTION_PROTOCOL T1134_SCALE_NOTE T1134_FIGURE_CONTINUATION'.split())
    files.update(E/(s+'.py') for s in 't1091_r1_exporter t1091_r1_cold t1091_r1_native_export t1093_gpu t1096_cold t1098_data t1098_fit t1102_packet t965_policy t1130_turn t1130_cold t1131_wheels t1132_r1 t1134_projection t1134_scale'.split())
    own=[E/('t1135_'+k+'.py') for k in ['io','velocity','independent']]+[D/'T1135_VELOCITY_PROTOCOL.md']
    pins={}
    for f in [*files,*own]:
        check(g)
        k=rel(f);h=x.sha(f)
        prior=[m[k] for m in ledgers if k in m]
        assert f in own or prior or f in [G/'RECEIPT.sha256',G/'SHA256.txt',G/'LOCAL_READBACK.json'],k
        assert all(v==h for v in prior),k
        pins[k]=h
    info=x.read(A)
    assert info['timestep']==.002 and info['jnt_type'][0]==0 and info['jnt_dofadr'][0]==info['jnt_qposadr'][0]==0
    assert x.sha(G/'STEPS.npy')==x.read(G/'INDEPENDENT.json')['steps']
    assert sum(min(z['steps'],900) for z in x.read(T/'CASES.json').values())==167841
    O.mkdir()
    x.write(REG,dict(pins=pins,tracks=paths,decisions=decisions,split='8 seen TRAIN families',prior_status=x.sha(STATUS),previous_exits=exit_count,
        cap=dict(episodes=192,stream_lines=172800,decision_frames=1344,poses=1344,forecast_points=172800,segments=576,seconds=210,seal_seconds=120,bytes=16*2**20),
        methods=['E','V','J'],first=601,last=900,threshold_m=.05,atol=1e-8,clock_atol=1e-10,packet_atol=3e-7,
        gates=['V lower FN separately on O and M with no lost positive or new false alert for rear or union',
            'V zero rear and union FN and FP','19 strict post-dominant or 19 strict pre-dominant'],
        resources=g.stats(),**x.identity(),**BASE))
    print('registered',len(pins),x.sha(REG))
def run(func):
    with x.locked(),ExitStack() as stack:
        lock=stack.enter_context((R.parent/'.stage_native_exclusive.lock').open('rb'))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running,activating','--no-legend'],text=True).strip()
        assert not (O/'RECEIPT.sha256').exists()
        g=x.Guard();check(g)
        if func is register:assert not O.exists()
        else:assert REG.exists()
        try:func(g,stack)
        except BaseException:
            x.write((O if O.exists() else D)/f'T1135_FAIL_{time.time_ns()}.json',dict(phase=func.__name__,trace=traceback.format_exc(),**BASE,**x.identity()))
            raise
if __name__=='__main__':
    assert sys.argv[1:]==['register']
    run(register)
