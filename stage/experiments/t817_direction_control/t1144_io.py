"""T1144 provenance, locks and bounded entry points only."""
import fcntl,subprocess,time,traceback,os,shutil
from contextlib import ExitStack
from pathlib import Path
import t1091_r1_exporter as x
R,D,E=x.RUNS,x.DOC,x.HERE
C=R/'t1143_triangle';O=R/'t1144_single';S=R/'t1098_readout/preflight';H=R/'t1136_handoff'
SETS={'F6':'t1109_fork','N6':'t1110_natural','N4':'t1111_early'}
P=D/'T1144_SINGLE_PROTOCOL.md';REG=O/'REGISTRATION.json';STATUS=x.ROOT/'stage/docs/RESEARCH_STATUS.md'
PRIOR='c379b6f9eecfd7a21d84bf5e6a32fad1b1bfb18360b26d829980ae62ec2c27ee'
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
    assert not list(O.glob('*FAIL*')) and not list(D.glob('T1144_FAIL*'))
def verify(pins,g):
    for k,h in pins.items():
        g.check();f=x.ROOT/k
        assert f.resolve().is_relative_to(x.ROOT) and x.sha(f)==h,k
def services():
    assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running,activating','--no-legend'],text=True).strip()
    for u in ('stage-t1137-hold.service','stage-t1140-rear.service','stage-t1142-corridor.service','stage-t1143-triangle.service','stage-t1144-single.service','stage-t1130-turn.service'):
        assert subprocess.check_output(['systemctl','--user','show',u,'-p','MainPID','--value'],text=True).strip()=='0'
def register(g,stack):
    assert not list(R.glob('t1144*')) and x.sha(P)=='7bb4edca8be6c19ef9e84310c4d2af386480756f72384d2a8424701ddf8b69e6'
    assert x.sha(STATUS)==x.read(C/'LOCAL_READBACK.json')['status_after']==PRIOR
    for n in [*range(8,16),*range(24,32)]:
        assert Path(f'/sys/devices/system/cpu/cpu{n}/topology/thread_siblings_list').read_text().strip()==f'{n%16},{n%16+16}'
    trusted={C:'9f5e5196fef55b8b84d5636e3b8c41317eba76703a9d17278507429141230cee',
        H:'f7889e5b94b264a5a55e1a7b40aa57a13b926a4f1063776167360df216c16928',
        R/'t1139_windows':'423488f1f7a9117dfd63c43021298fdc98da46f691e5898119600221ee41d89e',
        R/'t1140_rear':'a3d1f15f56c2ee20175caad52f2c46544afd9756bd39a96f762412d209cd004f',
        R/'t1110_natural/analysis':'821d4700b093594fa769899d4dacf8ee5e1410a03000dcc0d7b00ac4d43914dc',
        R/'t1111_early/analysis':'6fb445af2446ee38e2bb0258a01234ccf640536fdd9a6403b96017498e4f05e0',
        S.parent:'d1db2e247e4bd68974de390cfee821849b33de872583d661979a56e286c86a09'}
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
    files=[S/'manifest.jsonl',S/'support_contract.json',S/'INDEPENDENT.json',H/'REGISTRATION.json',C/'INDEPENDENT.json',
           E.parent/'retention_memory/resource_isolation.py',E.parent/'night_20261130_1201/stage1130_resources.py',E/'t1091_r1_exporter.py',E/'t1093_gpu.py']
    assert x.sha(files[0])=='6e99e5b334f1b583d973c13f4ff5ebfbd0650f5d33825da55941c1a489f2f07a'
    assert x.sha(files[1])=='290d3bea631135930b8a6d017b57efe7efb6ba50b9e168e18bee4a5ba5495d49'
    assert x.read(files[2])['status']=='PASS' and x.read(files[4])['status']=='PASS_INDEPENDENT_RECONSTRUCTION'
    files+=[D/(s+'.md') for s in 'T1091_MIN_REV1_PROTOCOL T1113_ACTOR_DECISION T1109_FORK_PROTOCOL T1110_NATURAL_PROTOCOL T1111_EARLY_PROTOCOL T1110_REPORT T1111_REPORT T1136_HANDOFF_REPORT T1139_WINDOWS_REPORT T1140_REAR_REPORT T1143_TRIANGLE_REPORT T1143_CLOSE_NOTE'.split()]
    actor='851888b5d0ea558f09f7575a4ce032de5c8906a3a9170e8e45e8725a0826dbd9'
    cards=x.read(R/SETS['F6']/'REGISTRATION.json')['cards'];inventory=x.read(H/'REGISTRATION.json')['inventory']
    assert len(cards)==32 and len({v['layout'] for v in cards.values()})==8
    assert all(x.partition(v['layout'])==v['split']=='TRAIN' and v['limit']==1800 for v in cards.values())
    paths={};lines=frames=0
    for tag,sub in SETS.items():
        d=R/sub;r=x.read(d/'REGISTRATION.json');cold=x.read(d/'cold/RESULT.json')
        assert r['cards']==cards and r['actor_sha']==actor and r['units']==x.sha(d/'FIELD_UNIT_MAP.json')=='abb2b2e0235c57f73ad8d6a1a80acd48b825a39ddcd649c92d0cc3a05000c89c'
        assert cold['status']=='PASS' and cold['episodes']==160 and x.read(d/'analysis/INDEPENDENT.json')['status']=='PASS_RECOMPUTATION'
        lines+=cold['steps'];frames+=cold['frames']
        files.extend(d/(s+'.json') for s in ['REGISTRATION','FIELD_UNIT_MAP','cold/RESULT','analysis/INDEPENDENT','analysis/RESULT'])
        for s in ['INDEPENDENT','RESULT']:old(x.read(d/('analysis/'+s+'.json')))
        starts=list((d/'physical').glob('slot*/START.json'));assert len(starts)==16
        for f in starts:old(x.read(f));files.append(f)
        for k in inventory:
            p=x.ROOT/k
            if p.parents[3]!=d:continue
            files.extend([p,p.with_name('ticks.jsonl.gz'),p.with_name('DONE.json')])
            paths[tag+':'+p.parent.name]=k
    assert len(paths)==480 and len(set(paths.values()))==480 and (lines,frames)==(669350,6792)
    for p in files:
        check(g);k=rel(p);h=x.sha(p);assert {b[k] for b in books if k in b}=={h},k
        pins[k]=h
    for p in [P,E/'t1144_io.py',E/'t1144_single.py',E/'t1144_audit.py']:pins[rel(p)]=x.sha(p)
    assert x.WINDOW==300 and x.DT==.002
    verify(pins,g);check(g);O.mkdir()
    x.write(REG,dict(pins=pins,paths=paths,actor=actor,prior_status=PRIOR,retired_predecessors=sorted(ids),split='8 seen TRAIN families, 32 cards',
        batches=SETS,clock_s=1e-10,tie=1e-10,tolerance=1e-8,history=6,window=300,lead=100,cap=1800,threshold_m=.05,gamma=1,
        radius=.0618029965255788,rank=644,entrance='N5 natural vs B4 only, no new physics or selection',
        limits=dict(seconds_per_route=210,seal_s=120,bytes=24*2**20,arms=480,lines=lines,frames=frames,edges=960,entrances=32,
                    manifest=4437,loo=677**2,distances=544*677,segments=992*677),
        gates='joint contact and clear split; natural rear to pass; N5 all 32 timely complete with two same-index neighbors. NO-GO regardless.',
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
            x.write((O if O.exists() else D)/('T1144_FAIL_'+str(time.time_ns())+'.json'),dict(trace=traceback.format_exc(),phase=fn.__name__,**x.identity(),**BASE))
            raise
if __name__=='__main__':run(register)
