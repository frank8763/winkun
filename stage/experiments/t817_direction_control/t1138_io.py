"""T1138. Shared locks and provenance only. No trajectory metrics."""
import fcntl,subprocess,time,traceback,sys,os
from contextlib import ExitStack
from pathlib import Path
import t1091_r1_exporter as x
R,D,E=x.RUNS,x.DOC,x.HERE
O=R/'t1138_timing';H=R/'t1137_hold';F=R/'t1136_handoff';T=R/'t1130_turn'
P=D/'T1138_TIMING_PROTOCOL.md';REG=O/'REGISTRATION.json';STATUS=x.ROOT/'stage/docs/RESEARCH_STATUS.md'
BASE=dict(actor_gate='NO-GO',physics=0,policy_queries=0,new_layouts=0,**x.BASE)
def rel(p):return str(p.relative_to(x.ROOT))
def get(k):return x.read(O/(k+'.json'))
def retired(d):
    p=Path('/proc',str(d['pid']),'stat')
    assert not p.exists() or int(p.read_text().rsplit(')',1)[1].split()[19])!=int(d['ticks'])
    return [int(d['pid']),int(d['ticks'])]
def check(g):
    g.check()
    assert not (O/'STOP').exists() and not (O/'RECEIPT.sha256').exists() and not list(O.glob('*FAIL*')) and not list(D.glob('T1138_FAIL*'))
def verify(pins,g):
    for k,h in pins.items():
        g.check()
        f=x.ROOT/k
        assert f.resolve().is_relative_to(x.ROOT) and x.sha(f)==h,k
def register(g,stack):
    assert not list(R.glob('t1138*')) and x.sha(P)=='bb655bd0dc1326d85b3958752651eaa6d75cc11d7a536d651e914f42831f2266'
    assert x.sha(STATUS)==x.read(H/'LOCAL_READBACK.json')['status_after']=='cc93c4f611ed2344618b7a3bd18fe60d1b52a115398d72706b9c4ae71a865a2e'
    for n in [*range(8,16),*range(24,32)]:
        assert Path(f'/sys/devices/system/cpu/cpu{n}/topology/thread_siblings_list').read_text().strip()==f'{n%16},{n%16+16}'
    for u in ('stage-t1137-hold.service','stage-t1138-timing.service'):
        assert subprocess.check_output(['systemctl','--user','show',u,'-p','MainPID','--value'],text=True).strip()=='0'
    trusted={H:'85c19539da164d04f07fdc4d428d18caf946dd8aa9c97b6fa3c2d4a54253293c',
        F:'f7889e5b94b264a5a55e1a7b40aa57a13b926a4f1063776167360df216c16928',
        T:'abe4d75c516f1fd29a22e9a15bf50ce2c9ef6e96fb0266f6d6f5388f7f3c8e52',
        R/'t1131_clearance':'8577e33917274923e07b30880f27023f077e30bb9367194f100ea377e68badef'}
    ids=set();books=[];pins={}
    for d,h in trusted.items():
        receipt=d/'RECEIPT.sha256';assert x.sha(receipt)==h;pins[rel(receipt)]=h
        for line in receipt.read_text().splitlines():
            assert x.sha(x.ROOT/line[66:])==line[:64];pins[line[66:]]=line[:64]
        v=x.read(d/'LOCAL_READBACK.json');assert x.sha(d/'SHA256.txt')==v['sha256_list']
        books.append({s[66:]:s[:64] for s in (d/'SHA256.txt').read_text().splitlines()})
        for p,t in v['retired']+[[v['pid'],v['ticks']]]:ids.add(tuple(retired(dict(pid=p,ticks=t))))
    old=x.read(T/'REGISTRATION.json');new=x.read(H/'REGISTRATION.json')
    assert old['actor_sha']==new['actor_sha']=='851888b5d0ea558f09f7575a4ce032de5c8906a3a9170e8e45e8725a0826dbd9'
    assert old['cards']==new['cards'] and old['units']==new['units'] and old['reward_terms']==new['reward_terms']
    assert x.read(H/'analysis/INDEPENDENT.json')['status']=='PASS_RECONSTRUCTION'
    assert x.read(H/'analysis/PAIRED.json')['status']=='PASS_PAIRED_ARITHMETIC'
    assert x.read(H/'cold/RESULT.json')['prefixes']==128 and x.read(H/'cold/RESULT.json')['status']=='PASS'
    assert x.read(T/'analysis/INDEPENDENT.json')['status']=='PASS_CONTINUED_AGGREGATION'
    cards=new['cards'];assert len(cards)==64 and len(set(z['layout'] for z in cards.values()))==8
    assert all(x.partition(z['layout'])==z['split']=='TRAIN' for z in cards.values())
    originals=x.read(R/'t1109_fork/REGISTRATION.json')['cards']
    assert len(originals)==32 and all(cards[k+'_O']==v and cards[k+'_M']['layout']==v['layout'] for k,v in originals.items())
    paths={};frozen=x.read(F/'FROZEN.json')['rows'];idx=x.read(R/'t1135_velocity/REGISTRATION.json')['decisions']
    for key,v in sorted(frozen.items()):
        n,b=key.split(':');assert n in cards and b in 'LR' and v['path']==idx[key]
        p,=list((H/'physical').glob('slot*/'+n+'-B'+str(' LR'.index(b))+'/ticks.jsonl.gz'))
        paths[key]=[rel((x.ROOT/v['path']).with_name('ticks.jsonl.gz')),rel(p)]
    assert len(paths)==128 and len(set(sum(paths.values(),[])))==256
    assert set(paths)==set(x.read(H/'analysis/CASES.json'))
    files=[x.ROOT/k for k in sum(paths.values(),[])]
    files+=[f.with_name('DONE.json') for f in files]
    files+=[H/(k+'.json') for k in ('REGISTRATION','FIELD_UNIT_MAP','SERVICE_EXIT','analysis/CASES','analysis/PAIRED','analysis/INDEPENDENT','analysis/RESULT','cold/RESULT')]
    files+=[T/(k+'.json') for k in ('REGISTRATION','analysis/CASES','analysis/INDEPENDENT','cold/RESULT')]
    files+=[F/'FROZEN.json',R/'t1109_fork/REGISTRATION.json',R/'t1135_velocity/REGISTRATION.json',
        E.parent/'retention_memory/resource_isolation.py',E.parent/'night_20261130_1201/stage1130_resources.py']
    files+=[D/(k+'.md') for k in 'T1091_MIN_REV1_PROTOCOL T1113_ACTOR_DECISION T1130_TURN_CONTINUATION T1131_CLEARANCE_REPORT T1137_HOLD_PROTOCOL T1137_HOLD_REPORT T1137_PAIRED_NOTE'.split()]
    files+=[E/(k+'.py') for k in 't1091_r1_exporter t1098_fit t1093_gpu t1137_cold t1137_score t1137_independent'.split()]
    for p in files:
        g.check();k=rel(p);h=x.sha(p);assert {b[k] for b in books if k in b}=={h},k
        pins[k]=h
    for p in [P,E/'t1138_io.py',E/'t1138_timing.py',E/'t1138_independent.py']:pins[rel(p)]=x.sha(p)
    assert x.WINDOW==300 and x.DT==.002
    verify(pins,g);check(g);O.mkdir()
    x.write(REG,dict(pins=pins,pairs=paths,actor=new['actor_sha'],prior_status=x.sha(STATUS),retired_predecessors=len(ids),
        split='seen T1109 TRAIN, eight families, same 32 O and 32 M cards, L/R paired',steps=[601,700,900,1800],
        limits=dict(rows_per_route=460800,common_steps_per_route=153600,seconds_per_route=210,seal_s=120,bytes=16*2**20),
        threshold_m=.05,tie=1e-10,tolerance=1e-8,clock_s=1e-10,
        fixed_gate='all six correct with no false changes or unknowns on 128 pairs; two durations scored separately',
        resources=g.stats(),**BASE,**x.identity()))
    print('registered',len(pins),len(ids),x.sha(REG))
def run(fn):
    with x.locked(),ExitStack() as stack:
        f=stack.enter_context((R.parent/'.stage_native_exclusive.lock').open('rb'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running,activating','--no-legend'],text=True).strip()
        g=x.Guard();check(g)
        if fn is register:assert not O.exists()
        else:
            v=x.read(REG);retired(v);assert x.sha(STATUS)==v['prior_status'];verify(v['pins'],g)
        try:fn(g,stack)
        except BaseException:
            x.write((O if O.exists() else D)/('T1138_FAIL_'+str(time.time_ns())+'.json'),dict(trace=traceback.format_exc(),phase=fn.__name__,**x.identity(),**BASE))
            raise
if __name__=='__main__':run(register)
