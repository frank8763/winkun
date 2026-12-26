"""Shared I/O and resource isolation only. No scientific geometry or event routines."""
from contextlib import ExitStack
from pathlib import Path
import fcntl,subprocess,sys,traceback,time
import t1091_r1_exporter as x
R,D,E=x.RUNS,x.DOC,x.HERE
O=R/'t1134_projection'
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
    assert not (O/'STOP').exists() and not list(O.glob('*FAIL*')) and not list(D.glob('T1134_FAIL*'))
def verify(pins,g):
    for k,h in pins.items():
        check(g)
        p=x.ROOT/k
        assert p.resolve().is_relative_to(x.ROOT) and x.sha(p)==h,k
def register(g,stack):
    assert not list(R.glob('t1134*')) and not list(D.glob('T1134_FAIL*'))
    assert x.sha(L/'RECEIPT.sha256')=='27ce0cfe194aae1a2da40a0a4bf82a0d4822ffbc1654079ec0762c1c03d99a8b'
    assert x.sha(STATUS)==x.read(L/'LOCAL_READBACK.json')['status_after']
    for j in range(8,16):
        assert Path(f'/sys/devices/system/cpu/cpu{j}/topology/thread_siblings_list').read_text().strip()==f'{j},{j+16}'
    ledgers=[];files=set();exit_count=0
    for root in [L,B,T,H]:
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
    for q in paths.values():
        assert q.endswith('/ticks.jsonl.gz') and len({w[q] for w in ledgers[1:]})==1
        files.add(x.ROOT/q)
    for folder,names in [(L,'REGISTRATION CASES IMPACT IMPACT_INDEPENDENT INDEPENDENT RESULT'),(B,'REGISTRATION CASES INDEPENDENT'),
                         (T,'REGISTRATION CASES INDEPENDENT'),(H,'REGISTRATION cold/RESULT analysis/CASES analysis/INDEPENDENT')]:
        files.update(folder/(s+'.json') for s in names.split())
    files.update([A,R/'t1132_pose_error/T1132_FAIL_1797599981991784247.json',E.parent/'retention_memory/resource_isolation.py',
                  E.parent/'night_20261130_1201/stage1130_resources.py'])
    files.update(D/(k+'.md') for k in 'T1091_MIN_REV1_PROTOCOL T1113_ACTOR_DECISION T1130_TURN_REPORT T1131_CLEARANCE_REPORT T1132_POSE_ERROR_REPORT T1133_HISTORY_REPORT T1133_HISTORY_PROTOCOL T1133_IMPACT_NOTE'.split())
    files.update(E/(s+'.py') for s in 't1091_r1_exporter t1091_r1_cold t1093_gpu t1096_cold t1098_data t1098_fit t1131_clearance t1132_r1 t1133_impact'.split())
    own=[E/('t1134_'+k+'.py') for k in ['io','projection','independent']]+[D/'T1134_PROJECTION_PROTOCOL.md']
    pins={}
    for f in [*files,*own]:
        check(g)
        k=rel(f);h=x.sha(f)
        for m in ledgers:
            if k in m:assert h==m[k],k
        pins[k]=h
    info=x.read(A)
    assert info['timestep']==.002 and info['geom_quat'][23]==[1,0,0,0]
    ids=[i for i,b in enumerate(info['geom_bodyid']) if b]
    for geom,sz in [(23,[.43,.27,.1]),(29,[.12,.035,0]),(31,[.12,.035,0])]:
        assert info['vehicle_geom_size'][ids.index(geom)]==sz and info['vehicle_geom_pos'][ids.index(geom)]==[0,0,0]
        if geom==23:continue
        body=info['geom_bodyid'][geom];j=info['body_jntadr'][body]
        assert info['body_parentid'][body]==1 and info['body_pos'][body]==[-.30,.27 if geom==29 else -.27,-.12]
        assert info['body_quat'][body]==[1,0,0,0] and info['jnt_axis'][j]==[0,1,0] and info['jnt_pos'][j]==[0,0,0]
        assert info['jnt_qposadr'][j]==(11 if geom==29 else 12) and info['geom_quat'][geom][2:]==[0,0]
    assert info['geom_quat'][29]==info['geom_quat'][31]
    assert sum(min(z['steps'],900) for z in x.read(T/'CASES.json').values())==167841
    O.mkdir()
    x.write(REG,dict(pins=pins,tracks=paths,split='8 seen TRAIN families',prior_status=x.sha(STATUS),previous_exits=exit_count,
        cap=dict(episodes=192,stream_lines=172800,window_steps=57600,synthetic=8,seconds=210,seal_seconds=120,bytes=16*2**20),
        methods=['P','C','F'],first=601,last=900,threshold_m=.05,atol=1e-8,clock_atol=1e-10,
        gates=['all 111 first steps exact and all 65 controls negative','every visible tick agrees including censored prefixes'],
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
            x.write((O if O.exists() else D)/f'T1134_FAIL_{time.time_ns()}.json',dict(phase=func.__name__,trace=traceback.format_exc(),**BASE,**x.identity()))
            raise
if __name__=='__main__':
    assert sys.argv[1:]==['register']
    run(register)
