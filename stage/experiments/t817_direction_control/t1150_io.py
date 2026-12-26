"""T1150 provenance, locks and bounded entry points only."""
import fcntl,subprocess,time,traceback,os,shutil
from contextlib import ExitStack
from pathlib import Path
import t1091_r1_exporter as x
R,D,E=x.RUNS,x.DOC,x.HERE
L=R/'t1149_tail';G=R/'t1134_projection';M=R/'t1128_factory/ASSEMBLY_CONTRACT.json'
BIN=x.V1/'assets/phase10_original_scene.mjb';O=R/'t1150_contact';H=R/'t1145_hazard';S=R/'t1097_returns'
P=D/'T1150_CONTACT_PROTOCOL.md';REG=O/'REGISTRATION.json';STATUS=x.ROOT/'stage/docs/RESEARCH_STATUS.md'
PRIOR='efd080e9834f5e0b955b7f39a9cb1203a2e5adb8e0bfae76b66964d97d263250'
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
    assert not list(O.glob('*FAIL*')) and not list(D.glob('T1150_FAIL*'))
def verify(pins,g):
    for k,h in pins.items():
        g.check();f=x.ROOT/k
        assert f.resolve().is_relative_to(x.ROOT) and x.sha(f)==h,k
def services():
    assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running,activating','--no-legend'],text=True).strip()
    for u in ('stage-t1150-contact.service','stage-t1149-tail.service','stage-t1146-clearance.service','stage-t1147-return-duration.service','stage-t1148-rank.service','stage-t1137-hold.service','stage-t1140-rear.service','stage-t1142-corridor.service','stage-t1143-triangle.service','stage-t1144-single.service','stage-t1145-hazard.service','stage-t1130-turn.service'):
        assert subprocess.check_output(['systemctl','--user','show',u,'-p','MainPID','--value'],text=True).strip()=='0'
PROTOCOL_HASH='b87423626335d164b6de4467d512634cf1d9a8a24c1ada0f4130eebb742b86e2'
def register(g,stack):
    assert not list(R.glob('t1150*')) and x.sha(P)==PROTOCOL_HASH
    for n in [*range(8,16),*range(24,32)]:
        assert Path(f'/sys/devices/system/cpu/cpu{n}/topology/thread_siblings_list').read_text().strip()==f'{n%16},{n%16+16}'
    pins={};exits=set()
    def pin(p,h=None):
        check(g);assert not p.is_symlink() and p.resolve().is_relative_to(x.ROOT)
        s=x.sha(p);assert h is None or h==s,p
        assert pins.setdefault(rel(p),s)==s
    def ledger(p,h):
        pin(p,h);return {line[66:]:line[:64] for line in p.read_text().splitlines()}
    rc=ledger(L/'RECEIPT.sha256','1e1b35db583117ef459f3af3e4afe5a35cebed405422737765d64ee594dec1dc')
    for key,val in rc.items():pin(x.ROOT/key,val)
    last=ledger(L/'SHA256.txt',rc[rel(L/'SHA256.txt')])
    assert len(last)==1357
    for key,val in last.items():pin(x.ROOT/key,val)
    ack=x.read(L/'LOCAL_READBACK.json')
    assert ack['status_after']==PRIOR==x.sha(STATUS) and STATUS.read_bytes().startswith((L/'STATUS_ENTRY.md').read_bytes())
    assert ack['status']=='LOCAL_READBACK_PASS' and ack['audit']=='PASS_INDEPENDENT_RECONSTRUCTION'
    prior=x.read(L/'REGISTRATION.json')
    exits.add(tuple(retired(ack)))
    for k,pair in ack['retired_by_role'].items():
        assert retired(x.read(L/(k+'.json')))==pair
        exits.add(tuple(pair))
    for pid,ticks in prior['retired_predecessors']:exits.add(tuple(retired(dict(pid=pid,ticks=ticks))))
    assert len(exits)==164
    cc=ledger(G/'RECEIPT.sha256','189fb9df8c7a8b0bdb385579357c82f2c544cf036f148046419c629cf250f33b')
    for k,h in cc.items():pin(x.ROOT/k,h)
    geom=ledger(G/'SHA256.txt',cc[rel(G/'SHA256.txt')])
    for p in [M,E/'t1134_io.py',E/'t1134_projection.py',E/'t1134_independent.py']:pin(p,geom[rel(p)])
    src=x.read(S/'REGISTRATION.json')['sources']
    for p in [BIN,E.parent/'t761_shared_native_transfer/t761_geometry.py',E/'t1096_cold.py',E/'t1091_r1_export_audit.py']:pin(p,src[rel(p)])
    actor=prior['actor'];paths=prior['paths']
    assert actor=='851888b5d0ea558f09f7575a4ce032de5c8906a3a9170e8e45e8725a0826dbd9'
    split=x.read(S/'split_manifest.json');assert [len(split[k]) for k in ('TRAIN','CALIBRATION','DEVELOPMENT','HOLDOUT')]==[32,20,12,8]
    assert len(paths)==len(set(paths.values()))==648
    assert {k.split('-V')[0] for k in paths}==set(split['TRAIN'])
    assert len({k[:-3] for k in paths})==72
    for key,root in paths.items():
        p=x.ROOT/root
        assert p.name==key and p.parents[2]==S and x.partition(key.split('-V')[0])=='TRAIN'
        for name in ('decisions.jsonl','ticks.jsonl.gz'):
            f=p/name;pin(f,last[rel(f)]);assert pins[rel(f)]==prior['pins'][rel(f)]
    for p in (P,E/'t1150_io.py',E/'t1150_contact.py',E/'t1150_audit.py'):pin(p)
    verify(pins,g);check(g);O.mkdir()
    x.write(REG,dict(pins=pins,paths=paths,actor=actor,retired_predecessors=sorted(exits),prior_status=PRIOR,split='T1097 TRAIN only',
        geometry=['J','D','C','F'],mask_bits=['longitudinal','lateral','yaw'],person=['estimated','measured'],
        gate='F exact first hit on every rear and no alarms on complete negatives',dt=.002,window=300,
        limits=dict(seconds_per_route=210,seal_s=120,bytes=32*2**20,episodes=648,ticks=583200,frames=5832,windows=2214,
            physical_rows=206869,static_forward=1944,pose_distances=10627200,fixtures=16,clock=1e-10,abs_tol_mm=1e-4),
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
            x.write((O if O.exists() else D)/('T1150_FAIL_'+str(time.time_ns())+'.json'),dict(trace=traceback.format_exc(),phase=fn.__name__,**x.identity(),**BASE))
            raise
if __name__=='__main__':run(register)
