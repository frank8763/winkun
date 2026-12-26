"""T1155 bounded provenance and read/write gates. No simulator or learner."""
import fcntl,subprocess,time,traceback
from contextlib import ExitStack
from pathlib import Path
import t1091_r1_exporter as x
R,D,E=x.RUNS,x.DOC,x.HERE
L=R/'t1150_contact';O=R/'t1155_motion';S=R/'t1097_returns'
P=D/'T1155_MOTION_PROTOCOL.md';REG=O/'REGISTRATION.json';STATUS=x.ROOT/'stage/docs/RESEARCH_STATUS.md'
PRIOR='cd940f69c5a2b1e9b3cf7e1dcedf65524e8ef34611557970ba45ccf66b243a70'
BASE=dict(actor_gate='NO-GO',physics=0,policy_queries=0,new_layouts=0,**x.BASE)
def rel(p):return str(p.relative_to(x.ROOT))
def get(k):return x.read(O/(k+'.json'))
def retired(d):
    p=Path('/proc',str(d['pid']),'stat')
    assert not p.exists() or int(p.read_text().rsplit(')',1)[1].split()[19])!=int(d['ticks'])
    return [int(d['pid']),int(d['ticks'])]
def check(g):
    g.check();assert time.monotonic()-g.start<210 and not (O/'STOP').exists() and not (O/'RECEIPT.sha256').exists()
    assert not list(O.glob('*FAIL*')) and not list(D.glob('T1155_FAIL*'))
def verify(pins,g):
    for k,h in pins.items():
        g.check();p=x.ROOT/k
        assert p.resolve().is_relative_to(x.ROOT) and x.sha(p)==h,k
def services():
    for u in ('stage-t1150-contact.service','stage-t1155-motion.service','stage-t1149-tail.service','stage-t1148-rank.service','stage-t1145-hazard.service','stage-t1140-rear.service','stage-t1130-turn.service'):
        assert subprocess.check_output(['systemctl','--user','show',u,'-p','MainPID','--value'],text=True).strip()=='0'
PROTOCOL_HASH='80afbfdf13aaccf0aea5d3ee49cfcd40d032339d2762ac58dd213916fce5e6ac'
def register(g,stack):
    assert not list(R.glob('t1155*')) and x.sha(P)==PROTOCOL_HASH
    for n in [*range(8,16),*range(24,32)]:
        assert Path(f'/sys/devices/system/cpu/cpu{n}/topology/thread_siblings_list').read_text().strip()==f'{n%16},{n%16+16}'
    pins={};exits=set()
    def pin(p,h=None):
        check(g);assert not p.is_symlink() and p.resolve().is_relative_to(x.ROOT)
        s=x.sha(p);assert h is None or h==s,p
        assert pins.setdefault(rel(p),s)==s
    def ledger(p,h):
        pin(p,h);return {line[66:]:line[:64] for line in p.read_text().splitlines()}
    # Read and verify all T1150 sources through its sealed SHA list.
    rc=ledger(L/'RECEIPT.sha256','6972e69825104903966094149203e8617e77475b072acd18887895412979bf35')
    for k,v in rc.items():pin(x.ROOT/k,v)
    old=ledger(L/'SHA256.txt',rc[rel(L/'SHA256.txt')]);assert len(old)==1389
    # Preserve the failed predecessor as an input artifact.
    failreg=x.ROOT/'stage/runs/t817_direction_control/t1151_motion/REGISTRATION.json';pin(failreg)
    failfiles=list((R/'t1151_motion').glob('T1151_FAIL_*'));assert len(failfiles)==1;pin(failfiles[0])
    prevfail=x.ROOT/'stage/docs/day_20261206/global_static_fixed_panel/T1152_FAIL_1797623674081836614.json';pin(prevfail)
    p3=x.ROOT/'stage/runs/t817_direction_control/t1153_motion/REGISTRATION.json';pin(p3)
    f3=list((R/'t1153_motion').glob('T1153_FAIL_*'));assert len(f3)==1;pin(f3[0])
    p4=x.ROOT/'stage/runs/t817_direction_control/t1154_motion/REGISTRATION.json';pin(p4)
    f4=list((R/'t1154_motion').glob('T1154_FAIL_*'));assert len(f4)==1;pin(f4[0])
    for k,v in old.items():pin(x.ROOT/k,v)
    ack=x.read(L/'LOCAL_READBACK.json');assert ack['status_after']==PRIOR==x.sha(STATUS)
    assert ack['status']=='LOCAL_READBACK_PASS' and ack['audit']=='PASS_INDEPENDENT_RECONSTRUCTION'
    exits.add(tuple(retired(ack)))
    for name,pair in ack['retired_by_role'].items():
        exits.add(tuple(retired(x.read(L/(name+'.json')))))
    prev=x.read(L/'REGISTRATION.json')
    for pid,ticks in prev['retired_predecessors']:exits.add(tuple(retired(dict(pid=pid,ticks=ticks))))
    assert len(exits)>=168
    paths=prev['paths'];assert len(paths)==648
    for key,root in paths.items():
        assert x.partition(key.split('-V')[0])=='TRAIN'
        for n in ('decisions.jsonl','ticks.jsonl.gz'):pin(x.ROOT/root/n,old[rel(x.ROOT/root/n)])
    for p in [P,E/'t1155_io.py',E/'t1155_motion.py',E/'t1155_audit.py']:pin(p)
    verify(pins,g);check(g);O.mkdir()
    x.write(REG,dict(pins=pins,paths=paths,actor=prev['actor'],retired_predecessors=sorted(exits),prior_status=PRIOR,
        split='T1097 TRAIN only',models=['B','H','A'],horizons=[100,200,300],
        limits=dict(seconds_per_route=210,seal_s=120,bytes=32*2**20,episodes=648,ticks=583200,frames=5832,windows=2214,
          valid_rows=664200,solves=64,clock=1e-10,abs_tol=1e-4),
        literature=['T1155 protocol searched Asadi ICML 2018, Somalwar et al. 2026, Deep Dynamics 2024'],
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
            x.write((O if O.exists() else D)/('T1155_FAIL_'+str(time.time_ns())+'.json'),dict(trace=traceback.format_exc(),phase=fn.__name__,**x.identity(),**BASE));raise
if __name__=='__main__':run(register)
