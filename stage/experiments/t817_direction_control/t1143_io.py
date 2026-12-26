"""T1143 provenance, locks and bounded entry points only."""
import fcntl,subprocess,time,traceback,os,shutil
from contextlib import ExitStack
from pathlib import Path
import t1091_r1_exporter as x
R,D,E=x.RUNS,x.DOC,x.HERE
C=R/'t1142_corridor';O=R/'t1143_triangle';H=R/'t1137_hold';W=R/'t1141_overlap';T=R/'t1130_turn';A=R/'t1131_clearance'
P=D/'T1143_TRIANGLE_PROTOCOL.md';REG=O/'REGISTRATION.json';STATUS=x.ROOT/'stage/docs/RESEARCH_STATUS.md'
PRIOR='de168d24aabcf3f17abbfcac04cca716f39ed499542dc75697bdc2ec59cd4657'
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
    assert not list(O.glob('*FAIL*')) and not list(D.glob('T1143_FAIL*'))
def verify(pins,g):
    for k,h in pins.items():
        g.check();f=x.ROOT/k
        assert f.resolve().is_relative_to(x.ROOT) and x.sha(f)==h,k
def services():
    assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running,activating','--no-legend'],text=True).strip()
    for u in ('stage-t1137-hold.service','stage-t1140-rear.service','stage-t1142-corridor.service','stage-t1143-triangle.service','stage-t1130-turn.service'):
        assert subprocess.check_output(['systemctl','--user','show',u,'-p','MainPID','--value'],text=True).strip()=='0'
def register(g,stack):
    assert not list(R.glob('t1143*')) and x.sha(P)=='bead73b2141224ffa10344f4653ec48e0fb9b22cd0b9b5acbc0f61813c6d77c1'
    assert x.sha(STATUS)==x.read(C/'LOCAL_READBACK.json')['status_after']==PRIOR
    for n in [*range(8,16),*range(24,32)]:
        assert Path(f'/sys/devices/system/cpu/cpu{n}/topology/thread_siblings_list').read_text().strip()==f'{n%16},{n%16+16}'
    trusted={W:'e050979dd009481082e1c3de0d58443a8742354a206558fc1e2a9d49a9875936',
        T:'abe4d75c516f1fd29a22e9a15bf50ce2c9ef6e96fb0266f6d6f5388f7f3c8e52',
        C:'3546aa4064074a2e6a21e8b755e346d864d1b2aec5d0c6c7213a0a7fb75c7a47',
        A:'8577e33917274923e07b30880f27023f077e30bb9367194f100ea377e68badef',
        H:'85c19539da164d04f07fdc4d428d18caf946dd8aa9c97b6fa3c2d4a54253293c'}
    ids=set();books=[];pins={}
    for d,h in trusted.items():
        receipt=d/'RECEIPT.sha256';assert x.sha(receipt)==h;pins[rel(receipt)]=h
        for line in receipt.read_text().splitlines():
            assert x.sha(x.ROOT/line[66:])==line[:64];pins[line[66:]]=line[:64]
        v=x.read(d/'LOCAL_READBACK.json');assert x.sha(d/'SHA256.txt')==v['sha256_list']
        books.append({s[66:]:s[:64] for s in (d/'SHA256.txt').read_text().splitlines()})
        for p,t in v['retired']+[[v['pid'],v['ticks']]]:ids.add(tuple(retired(dict(pid=p,ticks=t))))
    rec=W/'STATUS_RECOVERY.sha256';assert x.sha(rec)=='feba593f9ad5c9b20261dcc11b7e775a91a6befdc857922f5130f1a7ab2c2bf2'
    pins[rel(rec)]=x.sha(rec)
    for ln in rec.read_text().splitlines():pins[ln[66:]]=ln[:64]
    for k in ['STATUS_RECOVERY','STATUS_RECOVERY_PLAN']:ids.add(tuple(retired(x.read(W/(k+'.json')))))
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
    assert x.read(C/'INDEPENDENT.json')['status']=='PASS_INDEPENDENT_RECONSTRUCTION'
    assert x.read(W/'COMPONENT_INDEPENDENT.json')['status']=='PASS_ALGEBRA'
    assert x.read(T/'analysis/INDEPENDENT.json')['status']=='PASS_CONTINUED_AGGREGATION'
    assert x.read(T/'analysis/INDEPENDENT.json')['steps']==268588 and x.read(H/'cold/RESULT.json')['steps']==180563
    paths=x.read(A/'REGISTRATION.json')['paths'].copy()
    assert set(paths)=={n+':'+a for n in cards for a in 'NLR'}
    for k,(p,q) in pairs.items():
        assert paths[k]==p
        paths[k+'H']=q
    assert len(paths)==len(set(paths.values()))==320
    files=[x.ROOT/k for k in paths.values()];files+=[p.with_name('DONE.json') for p in files]
    files+=[T/(k+'.json') for k in ['REGISTRATION','analysis/CASES','analysis/INDEPENDENT','AUDIT_FAIL_1797597758312152399','SERVICE_EXIT']]
    files+=[H/(k+'.json') for k in ['REGISTRATION','cold/RESULT','analysis/CASES','analysis/INDEPENDENT','SERVICE_EXIT']]
    files+=[W/(k+'.json') for k in ['COMPONENTS','COMPONENT_INDEPENDENT','REGISTRATION','INDEPENDENT']]
    files+=[C/'INDEPENDENT.json',A/'REGISTRATION.json',R/'t1109_fork/REGISTRATION.json',
            E.parent/'retention_memory/resource_isolation.py',E.parent/'night_20261130_1201/stage1130_resources.py']
    files+=[D/(k+'.md') for k in 'T1091_MIN_REV1_PROTOCOL T1113_ACTOR_DECISION T1130_TURN_PROTOCOL T1130_TURN_REPORT T1130_TURN_CONTINUATION T1137_HOLD_PROTOCOL T1137_HOLD_REPORT T1141_COMPONENT_NOTE T1141_OVERLAP_REPORT T1141_OVERLAP_PROTOCOL T1142_CORRIDOR_REPORT T1142_CORRIDOR_PROTOCOL'.split()]
    files+=[E/(k+'.py') for k in 't1091_r1_exporter t1093_gpu'.split()]
    for p in files:
        g.check();k=rel(p);h=x.sha(p);assert {b[k] for b in books if k in b}=={h},k
        pins[k]=h
    for p in [P,E/'t1143_io.py',E/'t1143_triangle.py',E/'t1143_audit.py']:pins[rel(p)]=x.sha(p)
    assert x.WINDOW==300 and x.DT==.002
    verify(pins,g);check(g);O.mkdir()
    x.write(REG,dict(pins=pins,paths=paths,actor=w['actor'],prior_status=PRIOR,retired_predecessors=sorted(ids),
        split='seen TRAIN only, 8 families, 32 O + 32 M',order=['N','L','R','LH','RH'],first=101,cap=1800,gamma=1,
        limits=dict(arms=320,rows_per_route=576000,edges=640,triangles=640,shared_steps=1088000,seconds_per_route=210,seal_s=120,bytes=16*2**20),
        threshold_m=.05,tie=1e-10,tolerance=1e-8,clock_s=1e-10,
        gates='D additive and no strict cycles separately for NLR and all five. Each diagnostic requires every safety order strictly right and every control unchanged.',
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
            x.write((O if O.exists() else D)/('T1143_FAIL_'+str(time.time_ns())+'.json'),dict(trace=traceback.format_exc(),phase=fn.__name__,**x.identity(),**BASE))
            raise
if __name__=='__main__':run(register)
