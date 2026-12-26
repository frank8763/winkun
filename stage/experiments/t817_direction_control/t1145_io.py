"""T1145 provenance, locks and bounded entry points only."""
import fcntl,subprocess,time,traceback,os,shutil
from contextlib import ExitStack
from pathlib import Path
import t1091_r1_exporter as x
R,D,E=x.RUNS,x.DOC,x.HERE
C=R/'t1144_single';O=R/'t1145_hazard';H=R/'t1140_rear';S=R/'t1097_returns';N=R/'t1110_natural';M=R/'t1098_readout/preflight'
P=D/'T1145_HAZARD_PROTOCOL.md';REG=O/'REGISTRATION.json';STATUS=x.ROOT/'stage/docs/RESEARCH_STATUS.md'
PRIOR='b5e5a8b2a677d43a4d48d8e18a962439487f025f62ad556a9746dbc056cad57a'
BASE=dict(actor_gate='NO-GO',physics=0,policy_queries=0,new_layouts=0,**x.BASE)
def rel(p):return str(p.relative_to(x.ROOT))
def get(k):return x.read(O/(k+'.json'))
def retired(d):
    p=Path('/proc',str(d['pid']),'stat')
    assert not p.exists() or int(p.read_text().rsplit(')',1)[1].split()[19])!=int(d['ticks'])
    return [int(d['pid']),int(d['ticks'])]
def check(g):
    g.check()
    assert time.monotonic()-g.start<210 and not (O/'STOP').exists() and not (O/'RECEIPT.sha256').exists()
    assert not list(O.glob('*FAIL*')) and not list(D.glob('T1145_FAIL*'))
def verify(pins,g):
    for k,h in pins.items():
        g.check();f=x.ROOT/k
        assert f.resolve().is_relative_to(x.ROOT) and x.sha(f)==h,k
def services():
    assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running,activating','--no-legend'],text=True).strip()
    for u in ('stage-t1137-hold.service','stage-t1140-rear.service','stage-t1142-corridor.service','stage-t1143-triangle.service','stage-t1144-single.service','stage-t1145-hazard.service','stage-t1130-turn.service'):
        assert subprocess.check_output(['systemctl','--user','show',u,'-p','MainPID','--value'],text=True).strip()=='0'
def register(g,stack):
    assert not list(R.glob('t1145*')) and x.sha(P)=='9e75c885ee25bbe46fcbc1c235f1b6c78929bf57223ca4863768bb6ec9eb3b73'
    assert x.sha(STATUS)==x.read(C/'LOCAL_READBACK.json')['status_after']==PRIOR
    for n in [*range(8,16),*range(24,32)]:
        assert Path(f'/sys/devices/system/cpu/cpu{n}/topology/thread_siblings_list').read_text().strip()==f'{n%16},{n%16+16}'
    trusted={C:'a675a72761248c0864b39db130fbb435c20188f4f032a683a744597b45812f41',
        H:'a3d1f15f56c2ee20175caad52f2c46544afd9756bd39a96f762412d209cd004f',
        R/'t1139_windows':'423488f1f7a9117dfd63c43021298fdc98da46f691e5898119600221ee41d89e',
        M.parent:'d1db2e247e4bd68974de390cfee821849b33de872583d661979a56e286c86a09'}
    pins={};books=[];ids=set()
    def old(v):ids.add(tuple(retired(v)))
    for d,h in trusted.items():
        f=d/'LOCAL_READBACK.json';b=d/'SHA256.txt';ack=d/'RECEIPT.sha256'
        if ack.exists():
            assert x.sha(ack)==h;pins[rel(ack)]=h
            for s in ack.read_text().splitlines():assert x.sha(x.ROOT/s[66:])==s[:64];pins[s[66:]]=s[:64]
        else:assert x.sha(f)==h
        v=x.read(f);assert x.sha(b)==v['sha256_list'];pins[rel(b)]=x.sha(b);pins[rel(f)]=x.sha(f)
        if 'pid' in v:old(v)
        for p,t in v.get('retired',v.get('retired_pid_startticks',[])):old(dict(pid=p,ticks=t))
        books.append({s[66:]:s[:64] for s in b.read_text().splitlines()})
    files=[M/'manifest.jsonl',M/'label_contract.json',M/'INDEPENDENT.json',E.parent/'retention_memory/resource_isolation.py',
           E.parent/'night_20261130_1201/stage1130_resources.py',S/'split_manifest.json']
    assert x.sha(files[0])=='6e99e5b334f1b583d973c13f4ff5ebfbd0650f5d33825da55941c1a489f2f07a'
    assert x.read(files[2])['status']=='PASS' and x.read(files[1])['horizon_steps']==300
    files.extend(E/(s+'.py') for s in 't1091_r1_exporter t1093_gpu t1095_gate_v2 t1097_returns t1098_data t1098_fit t1139_suffix t1140_rear'.split())
    files.extend(D/(s+'.md') for s in 'T1095_LAYOUT_RISK_Q_PROTOCOL T1097_RETURNS_PROTOCOL T1098_READOUT_PROTOCOL T1098_GATE_REPORT T1091_MIN_REV1_PROTOCOL T1113_ACTOR_DECISION T1139_SUFFIX_NOTE T1140_REAR_REPORT T1140_AUDIT_CONTINUATION T1144_SINGLE_PROTOCOL T1144_SINGLE_REPORT'.split())
    actor='851888b5d0ea558f09f7575a4ce032de5c8906a3a9170e8e45e8725a0826dbd9'
    for p in [H,C]:
        files.extend(p/(s+'.json') for s in ['REGISTRATION','INDEPENDENT','RESULT'])
        a=x.read(p/'REGISTRATION.json');assert a['actor']==actor
        assert x.read(p/'INDEPENDENT.json')['status']=='PASS_INDEPENDENT_RECONSTRUCTION'
        for pid,t in a['retired_predecessors']:old(dict(pid=pid,ticks=t))
    paths=x.read(H/'REGISTRATION.json')['paths'].copy()
    assert len(paths)==648
    extra={k[3:]:rel((x.ROOT/v).parent) for k,v in x.read(C/'REGISTRATION.json')['paths'].items() if k.startswith('N6:')}
    paths.update(extra);assert len(extra)==160 and len(paths)==len(set(paths.values()))==808
    split=x.read(S/'split_manifest.json');assert [len(split[k]) for k in ('TRAIN','CALIBRATION','DEVELOPMENT','HOLDOUT')]==[32,20,12,8]
    for folder,n,arms in [(S,72,9),(N,32,5)]:
        a=x.read(folder/'REGISTRATION.json')
        files.extend(folder/f for f in ['REGISTRATION.json','FIELD_UNIT_MAP.json','cold/RESULT.json'])
        assert a['actor_sha']==actor and a['units']==x.sha(folder/'FIELD_UNIT_MAP.json') and x.read(folder/'cold/RESULT.json')['status']=='PASS'
        cards={k:v for k,v in a['cards'].items() if v['split']=='TRAIN'};assert len(cards)==n
        assert all(x.partition(c['layout'])=='TRAIN' and c['limit']==(900 if folder==S else 1800) for c in cards.values())
        if folder==S:assert set(split['TRAIN'])=={v['layout'] for v in cards.values()}
        for k in cards:
            for b in range(arms):
                key=k+'-B'+str(b);p=x.ROOT/paths[key]
                assert p.name==key and p.parents[2]==folder;files.append(p/'decisions.jsonl')
                if folder==S or not b:files.extend([p/'DONE.json',p/'ticks.jsonl.gz'])
    for p in files:
        check(g);k=rel(p);h=x.sha(p);assert {b[k] for b in books if k in b}=={h},k
        pins[k]=h
    for p,h in [(D/'T1093_LOCAL_PROTOCOL.md','4dc28ca9711993466b2d7c06a7d9ab0f12946c1981599d725dd3f29339af6b1b'),
                (E/'t1093_local.py','f310ea2b6779b70e5fe4fd9c6fdf8092b04d99c92a56ced4fc28b1bbf526bdc5')]:
        assert x.sha(p)==h;pins[rel(p)]=h
    for p in [P,E/'t1145_io.py',E/'t1145_hazard.py',E/'t1145_loss.py',E/'t1145_audit.py']:pins[rel(p)]=x.sha(p)
    verify(pins,g);check(g);assert x.WINDOW==300 and x.DT==.002;O.mkdir()
    x.write(REG,dict(pins=pins,paths=paths,actor=actor,prior_status=PRIOR,retired_predecessors=sorted(ids),split='T1097 TRAIN only, T1110 TRAIN controls separate',
        lengths=[100,100,100],window=300,lead=100,threshold_m=.05,probe=[[0.,.4],[-1.,-.2],[.75,-.6]],mass_tol=1e-12,tol=1e-10,return_tol=1e-8,
        limits=dict(seconds_per_route=210,seal_s=120,bytes=32*2**20,episodes=680,decisions=808,frames=8712,ticks=640800,rows=2246,
                   segments=6738,synthetic=60,rejected=2,manifest=4437,pairs=2592,backward_on_inputs=2),
        gates='Exact labels and masks. Contrast requires nonempty and full distinction for each terminal outcome. Original rear needs collision-free double clearance. Never trains.',
        resources=g.stats(),**BASE,**x.identity()))
    print('registered',len(pins),len(ids),x.sha(REG))
def run(fn):
    with x.locked(),ExitStack() as stack:
        f=stack.enter_context((R.parent/'.stage_native_exclusive.lock').open('rb'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        services();g=x.Guard();check(g);assert x.sha(STATUS)==PRIOR
        if fn is register:assert not O.exists()
        else:
            v=x.read(REG);retired(v);assert x.sha(STATUS)==v['prior_status'];verify(v['pins'],g)
        try:fn(g,stack)
        except BaseException:
            x.write((O if O.exists() else D)/('T1145_FAIL_'+str(time.time_ns())+'.json'),dict(trace=traceback.format_exc(),phase=fn.__name__,**x.identity(),**BASE))
            raise
if __name__=='__main__':run(register)
