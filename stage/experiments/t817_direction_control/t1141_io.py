"""T1141 provenance, locks and bounded entry points only."""
import fcntl,subprocess,time,traceback,os,shutil
from contextlib import ExitStack
from pathlib import Path
import t1091_r1_exporter as x
R,D,E=x.RUNS,x.DOC,x.HERE
O=R/'t1141_overlap';H=R/'t1137_hold';W=R/'t1138_timing';T=R/'t1130_turn';A=R/'t1140_rear'
P=D/'T1141_OVERLAP_PROTOCOL.md';REG=O/'REGISTRATION.json';STATUS=x.ROOT/'stage/docs/RESEARCH_STATUS.md'
PRIOR='e89fdaa8d6993376f6c45041a074d9b4b52a21b148418b568e2fb3b41f4312d4'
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
    assert not list(O.glob('*FAIL*')) and not list(D.glob('T1141_FAIL*'))
def verify(pins,g):
    for k,h in pins.items():
        g.check();f=x.ROOT/k
        assert f.resolve().is_relative_to(x.ROOT) and x.sha(f)==h,k
def services():
    assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running,activating','--no-legend'],text=True).strip()
    for u in ('stage-t1137-hold.service','stage-t1140-rear.service','stage-t1141-overlap.service'):
        assert subprocess.check_output(['systemctl','--user','show',u,'-p','MainPID','--value'],text=True).strip()=='0'
def register(g,stack):
    assert not list(R.glob('t1141*')) and x.sha(P)=='e45dbce15db0e4a26a8dc336a86d135bbc2dc7b16dd561c7a4cb1147768c74a1'
    assert x.sha(STATUS)==x.read(A/'LOCAL_READBACK.json')['status_after']==PRIOR
    for n in [*range(8,16),*range(24,32)]:
        assert Path(f'/sys/devices/system/cpu/cpu{n}/topology/thread_siblings_list').read_text().strip()==f'{n%16},{n%16+16}'
    trusted={A:'a3d1f15f56c2ee20175caad52f2c46544afd9756bd39a96f762412d209cd004f',
        R/'t1139_windows':'423488f1f7a9117dfd63c43021298fdc98da46f691e5898119600221ee41d89e',
        W:'127baa82f803663171c65c5253b1952c05cf3da07ef253610d94c30c0fa736ca',
        H:'85c19539da164d04f07fdc4d428d18caf946dd8aa9c97b6fa3c2d4a54253293c',
        T:'abe4d75c516f1fd29a22e9a15bf50ce2c9ef6e96fb0266f6d6f5388f7f3c8e52'}
    ids=set();books=[];pins={}
    for d,h in trusted.items():
        receipt=d/'RECEIPT.sha256';assert x.sha(receipt)==h;pins[rel(receipt)]=h
        for line in receipt.read_text().splitlines():
            assert x.sha(x.ROOT/line[66:])==line[:64];pins[line[66:]]=line[:64]
        v=x.read(d/'LOCAL_READBACK.json');assert x.sha(d/'SHA256.txt')==v['sha256_list']
        books.append({s[66:]:s[:64] for s in (d/'SHA256.txt').read_text().splitlines()})
        for p,t in v['retired']+[[v['pid'],v['ticks']]]:ids.add(tuple(retired(dict(pid=p,ticks=t))))
    old=x.read(T/'REGISTRATION.json');new=x.read(H/'REGISTRATION.json')
    w=x.read(W/'REGISTRATION.json');pairs=w['pairs']
    assert old['actor_sha']==new['actor_sha']==w['actor']=='851888b5d0ea558f09f7575a4ce032de5c8906a3a9170e8e45e8725a0826dbd9'
    assert old['cards']==new['cards'] and old['units']==new['units'] and old['reward_terms']==new['reward_terms']
    assert new['reward_terms'][6]=='proximity' and x.read(H/'cold/RESULT.json')['status']=='PASS'
    assert x.read(H/'analysis/INDEPENDENT.json')['status']=='PASS_RECONSTRUCTION'
    assert x.read(W/'INDEPENDENT.json')['status']=='PASS_INDEPENDENT_RECONSTRUCTION'
    cards=new['cards'];assert len(cards)==64 and len(set(z['layout'] for z in cards.values()))==8
    assert all(x.partition(z['layout'])==z['split']=='TRAIN' and z['limit']==1800 for z in cards.values())
    originals=x.read(R/'t1109_fork/REGISTRATION.json')['cards']
    assert len(originals)==32 and all(cards[k+'_O']==v and cards[k+'_M']['layout']==v['layout'] for k,v in originals.items())
    assert set(pairs)=={n+':'+d for d in 'LR' for n in cards}==set(x.read(H/'analysis/CASES.json'))
    files=[x.ROOT/k for k in sum(pairs.values(),[])];assert len(files)==len(set(files))==256
    files+=[p.with_name('DONE.json') for p in files]
    files+=[H/(k+'.json') for k in ('REGISTRATION','FIELD_UNIT_MAP','SERVICE_EXIT','analysis/CASES','analysis/PAIRED','analysis/INDEPENDENT','cold/RESULT')]
    files+=[W/'REGISTRATION.json',W/'INDEPENDENT.json',T/'REGISTRATION.json',R/'t1109_fork/REGISTRATION.json',
        E.parent/'retention_memory/resource_isolation.py',E.parent/'night_20261130_1201/stage1130_resources.py']
    files+=[D/(k+'.md') for k in 'T1091_MIN_REV1_PROTOCOL T1113_ACTOR_DECISION T1130_TURN_REPORT T1131_CLEARANCE_REPORT T1137_HOLD_PROTOCOL T1137_HOLD_REPORT T1138_TIMING_REPORT T1139_WINDOWS_REPORT T1140_REAR_REPORT T1140_SEAL_NOTE T1140_AUDIT_CONTINUATION'.split()]
    files+=[E/(k+'.py') for k in 't1091_r1_exporter t1093_gpu t1137_cold t1137_score t1137_independent'.split()]
    for p in files:
        g.check();k=rel(p);h=x.sha(p);assert {b[k] for b in books if k in b}=={h},k
        pins[k]=h
    pins[rel(D/'T1125_SHIFT_REPORT.md')]='0262c67dcb23f5644dbed5f500c6c449cbe06490f6c5947485a16975d4b1983e'
    for p in [P,E/'t1141_io.py',E/'t1141_overlap.py',E/'t1141_audit.py']:pins[rel(p)]=x.sha(p)
    assert x.WINDOW==300 and x.DT==.002
    verify(pins,g);check(g);O.mkdir()
    x.write(REG,dict(pins=pins,pairs=pairs,actor=w['actor'],prior_status=PRIOR,retired_predecessors=sorted(ids),
        split='T1109 seen TRAIN only, 8 families, 32 O + 32 M, LB LH RB RH',steps=[601,700,900,1800],
        limits=dict(rows_per_route=460800,pair_steps=153600,card_steps=76800,seconds_per_route=210,seal_s=120,bytes=16*2**20),
        threshold_m=.05,tie=1e-10,tolerance=1e-8,clock_s=1e-10,
        gates='all 15 front overlap, all 15 by 900, U exact no false changes, removing currently-clear P difference strictly orders 6 + 9',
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
            x.write((O if O.exists() else D)/('T1141_FAIL_'+str(time.time_ns())+'.json'),dict(trace=traceback.format_exc(),phase=fn.__name__,**x.identity(),**BASE))
            raise
if __name__=='__main__':run(register)
