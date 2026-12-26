"""T1149 provenance, locks and bounded entry points only."""
import fcntl,subprocess,time,traceback,os,shutil
from contextlib import ExitStack
from pathlib import Path
import t1091_r1_exporter as x
R,D,E=x.RUNS,x.DOC,x.HERE
L=R/'t1148_rank';O=R/'t1149_tail';H=R/'t1145_hazard';S=R/'t1097_returns'
P=D/'T1149_TAIL_PROTOCOL.md';REG=O/'REGISTRATION.json';STATUS=x.ROOT/'stage/docs/RESEARCH_STATUS.md'
PRIOR='594e473c94c7a7edb483df9befa3b2a73227a02e3aa8e9d39c9f0b664c6fa502'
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
    assert not list(O.glob('*FAIL*')) and not list(D.glob('T1149_FAIL*'))
def verify(pins,g):
    for k,h in pins.items():
        g.check();f=x.ROOT/k
        assert f.resolve().is_relative_to(x.ROOT) and x.sha(f)==h,k
def services():
    assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running,activating','--no-legend'],text=True).strip()
    for u in ('stage-t1149-tail.service','stage-t1146-clearance.service','stage-t1147-return-duration.service','stage-t1148-rank.service','stage-t1137-hold.service','stage-t1140-rear.service','stage-t1142-corridor.service','stage-t1143-triangle.service','stage-t1144-single.service','stage-t1145-hazard.service','stage-t1130-turn.service'):
        assert subprocess.check_output(['systemctl','--user','show',u,'-p','MainPID','--value'],text=True).strip()=='0'
PROTOCOL_HASH='0d93b5c33060978f04bbf9eb229598597f53e73970f4d319c63b9a5e59c4f03b'
def register(g,stack):
    assert not list(R.glob('t1149*')) and x.sha(P)==PROTOCOL_HASH
    for n in [*range(8,16),*range(24,32)]:
        assert Path(f'/sys/devices/system/cpu/cpu{n}/topology/thread_siblings_list').read_text().strip()==f'{n%16},{n%16+16}'
    pins={};exits=set()
    def pin(p,h=None):
        check(g);assert not p.is_symlink() and p.resolve().is_relative_to(x.ROOT)
        s=x.sha(p);assert h is None or h==s,p
        assert pins.setdefault(rel(p),s)==s
    def ledger(p,h):
        pin(p,h);return {line[66:]:line[:64] for line in p.read_text().splitlines()}
    rc=ledger(L/'RECEIPT.sha256','f5749db79960066f9205f3f7947be40e23e5a045e89c1ab9e3c5813df90bbb47')
    for key,val in rc.items():pin(x.ROOT/key,val)
    last=ledger(L/'SHA256.txt',rc[rel(L/'SHA256.txt')])
    book=ledger(H/'SHA256_R1.txt',last[rel(H/'SHA256_R1.txt')])
    for p in [L/'REGISTRATION.json',L/'STATUS_ENTRY.md',L/'RESULT.json',L/'INDEPENDENT.json',
              L/'START.json',L/'AUDIT_START.json',L/'CLOSE_PLAN.json',H/'REGISTRATION.json',H/'LOCAL_READBACK_R1.json',
              D/'T1148_RANK_REPORT.md',D/'T1148_PRIOR_CORRECTION.md',D/'T1148_RANK_PROTOCOL.md']:pin(p,last[rel(p)])
    ack=x.read(L/'LOCAL_READBACK.json')
    assert ack['status_after']==PRIOR==x.sha(STATUS) and STATUS.read_bytes().startswith((L/'STATUS_ENTRY.md').read_bytes())
    assert ack['status']=='LOCAL_READBACK_PASS' and x.read(H/'LOCAL_READBACK_R1.json')['identity_audit']=='PASS_IDENTITY_AUDIT'
    def ended(z):exits.add(tuple(retired(z)))
    ended(ack)
    for name,pair in ack['retired_by_role'].items():
        z=x.read(L/(name+'.json'));assert retired(z)==pair;ended(z)
    for pid,t in x.read(L/'REGISTRATION.json')['retired_predecessors']:ended(dict(pid=pid,ticks=t))
    for p in [H/'CASES.json',H/'INDEPENDENT.json',S/'split_manifest.json',S/'REGISTRATION.json',S/'FIELD_UNIT_MAP.json',
              E.parent/'retention_memory/resource_isolation.py',E.parent/'night_20261130_1201/stage1130_resources.py',
              *[E/(k+'.py') for k in 't1091_r1_exporter t1093_gpu t1097_returns t1098_fit t1098_data t1140_rear'.split()],
              *[D/(k+'.md') for k in 'T1097_RETURNS_PROTOCOL T1098_GATE_REPORT T1091_MIN_REV1_PROTOCOL T1113_ACTOR_DECISION T1140_REAR_REPORT T1140_AUDIT_CONTINUATION T1145_HAZARD_REPORT T1145_IDENTITY_CORRECTION'.split()]]:
        pin(p,book[rel(p)])
    for k in 'T1104_REWARD_PROTOCOL T1132_POSE_ERROR_REPORT T1133_HISTORY_REPORT T1134_PROJECTION_REPORT T1135_VELOCITY_REPORT T1140_SEAL_NOTE T1144_SINGLE_REPORT'.split():pin(D/(k+'.md'))
    prior=x.read(H/'REGISTRATION.json')
    assert x.read(H/'INDEPENDENT.json')['status']=='PASS_INDEPENDENT_RECONSTRUCTION'
    actor=prior['actor'];assert actor=='851888b5d0ea558f09f7575a4ce032de5c8906a3a9170e8e45e8725a0826dbd9'
    paths={k:v for k,v in prior['paths'].items() if k.startswith('T1097-')}
    split=x.read(S/'split_manifest.json');assert [len(split[k]) for k in ('TRAIN','CALIBRATION','DEVELOPMENT','HOLDOUT')]==[32,20,12,8]
    assert len(paths)==len(set(paths.values()))==648
    assert {k.split('-V')[0] for k in paths}==set(split['TRAIN'])
    assert len({k[:-3] for k in paths})==72
    for key,root in paths.items():
        p=x.ROOT/root
        assert p.name==key and p.parents[2]==S and x.partition(key.split('-V')[0])=='TRAIN'
        for name in ('decisions.jsonl','ticks.jsonl.gz'):
            f=p/name;pin(f,book[rel(f)]);assert pins[rel(f)]==prior['pins'][rel(f)]
    for p in (P,E/'t1149_io.py',E/'t1149_tail.py',E/'t1149_audit.py'):pin(p)
    verify(pins,g);check(g);O.mkdir()
    x.write(REG,dict(pins=pins,paths=paths,actor=actor,retired_predecessors=sorted(exits),prior_status=PRIOR,split='T1097 TRAIN only',
        forecasts=['A','B','P','V','J'],visible='A and B only, six frames, 0:48 and 53:56',late=[299,300],dt=.002,window=300,
        gate='B all tail observed and 0<=actual-forecast<=1, strict increase vs A, no extra FP or missing on full negatives',
        limits=dict(seconds_per_route=210,seal_s=120,bytes=32*2**20,episodes=648,ticks=583200,frames=5832,windows=2214,
                    projections=6642000,fixtures=16,clock=1e-10,abs_tol=1e-7),
        resources=g.stats(),**BASE,**x.identity()))
    print('registered',len(pins),len(exits),x.sha(REG))
def run(fn):
    with x.locked(),ExitStack() as stack:
        f=stack.enter_context((R.parent/'.stage_native_exclusive.lock').open('rb'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        services();g=x.Guard();check(g);assert x.sha(STATUS)==PRIOR
        if fn is register:assert not O.exists()
        else:
            v=x.read(REG);retired(v);assert x.sha(STATUS)==v['prior_status'];verify(v['pins'],g)
        try:fn(g,stack)
        except BaseException:
            x.write((O if O.exists() else D)/('T1149_FAIL_'+str(time.time_ns())+'.json'),dict(trace=traceback.format_exc(),phase=fn.__name__,**x.identity(),**BASE))
            raise
if __name__=='__main__':run(register)
