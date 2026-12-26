"""T1140. Shared locks and provenance only. No trajectory metrics."""
import fcntl,subprocess,time,traceback,sys,os
from contextlib import ExitStack
from pathlib import Path
import t1091_r1_exporter as x
R,D,E=x.RUNS,x.DOC,x.HERE
O=R/'t1140_rear';S=R/'t1097_returns';A=R/'t1098_readout';W=R/'t1139_windows'
P=D/'T1140_REAR_PROTOCOL.md';REG=O/'REGISTRATION.json';STATUS=x.ROOT/'stage/docs/RESEARCH_STATUS.md'
BASE=dict(actor_gate='NO-GO',physics=0,policy_queries=0,new_layouts=0,**x.BASE)
def rel(p):return str(p.relative_to(x.ROOT))
def get(k):return x.read(O/(k+'.json'))
def retired(d):
    p=Path('/proc',str(d['pid']),'stat')
    assert not p.exists() or int(p.read_text().rsplit(')',1)[1].split()[19])!=int(d['ticks'])
    return [int(d['pid']),int(d['ticks'])]
def check(g):
    g.check()
    assert not (O/'STOP').exists() and not (O/'RECEIPT.sha256').exists() and not list(O.glob('*FAIL*')) and not list(D.glob('T1140_FAIL*'))
def verify(pins,g):
    for k,h in pins.items():
        g.check()
        f=x.ROOT/k
        assert f.resolve().is_relative_to(x.ROOT) and x.sha(f)==h,k
def register(g,stack):
    import shutil
    assert not list(R.glob('t1140*')) and x.sha(P)=='d0fd654b1415ba771e26921ffd69a5a547ee1c949b6713213eace191e77c0e5a'
    assert x.sha(STATUS)==x.read(W/'LOCAL_READBACK.json')['status_after']=='c8ad57d3814a763b21b4fa573b9b2ce24866912e65c7216cede0aaa7778a3ada'
    for n in [*range(8,16),*range(24,32)]:
        assert Path(f'/sys/devices/system/cpu/cpu{n}/topology/thread_siblings_list').read_text().strip()==f'{n%16},{n%16+16}'
    for u in ['stage-t1137-hold.service','stage-t1139-windows.service','stage-t1140-rear.service']:
        assert subprocess.check_output(['systemctl','--user','show',u,'-p','MainPID','--value'],text=True).strip()=='0'
    assert shutil.disk_usage(R).free>=40*2**30 and x.WINDOW==300 and x.DT==.002
    ids=set();books=[];pins={}
    for d,h in [(W,'423488f1f7a9117dfd63c43021298fdc98da46f691e5898119600221ee41d89e'),
        (R/'t1133_history','27ce0cfe194aae1a2da40a0a4bf82a0d4822ffbc1654079ec0762c1c03d99a8b')]:
        receipt=d/'RECEIPT.sha256';assert x.sha(receipt)==h;pins[rel(receipt)]=h
        for line in receipt.read_text().splitlines():
            assert x.sha(x.ROOT/line[66:])==line[:64];pins[line[66:]]=line[:64]
        v=x.read(d/'LOCAL_READBACK.json');assert x.sha(d/'SHA256.txt')==v['sha256_list']
        books.append({s[66:]:s[:64] for s in (d/'SHA256.txt').read_text().splitlines()})
        for p,t in v['retired']+[[v['pid'],v['ticks']]]:ids.add(tuple(retired(dict(pid=p,ticks=t))))
    ack=A/'LOCAL_READBACK.json';ledger=A/'SHA256.txt'
    assert x.sha(ack)=='d1db2e247e4bd68974de390cfee821849b33de872583d661979a56e286c86a09'
    assert x.sha(ledger)==x.read(ack)['sha256_list']=='923f9ce5c2ed4f1150f2255cd2db5fdc04d267575c2c50cd3b53b14c637d3e04'
    for p in (ack,ledger):pins[rel(p)]=x.sha(p)
    books.append({s[66:]:s[:64] for s in ledger.read_text().splitlines()})
    reg=x.read(S/'REGISTRATION.json');train=x.read(S/'split_manifest.json')['TRAIN']
    assert reg['actor_sha']==x.read(W/'REGISTRATION.json')['actor']=='851888b5d0ea558f09f7575a4ce032de5c8906a3a9170e8e45e8725a0826dbd9'
    assert reg['units']==x.sha(S/'FIELD_UNIT_MAP.json') and x.read(S/'cold/RESULT.json')['status']=='PASS'
    cards={k:v for k,v in reg['cards'].items() if v['split']=='TRAIN'}
    assert len(cards)==72 and len(train)==32 and set(train)=={c['layout'] for c in cards.values()}
    assert all(x.partition(f)=='TRAIN' for f in train)
    paths={};files=[S/p for p in ['REGISTRATION.json','split_manifest.json','FIELD_UNIT_MAP.json','cold/RESULT.json']]
    for d in [S/'physical',S/'cold/fresh']:
        for p in [d/'START.json',*sorted(d.glob('slot*/START.json'))]:
            ids.add(tuple(retired(x.read(p))));files.append(p)
    for name,card in cards.items():
        assert name==card['layout']+'-V'+str(card['speed']) and card['limit']==900
        for b in range(9):
            key=name+'-B'+str(b);p,=(S/'physical').glob('slot*/'+key)
            paths[key]=rel(p);files.extend(p/n for n in ('ticks.jsonl.gz','decisions.jsonl','DONE.json'))
    assert len(paths)==648
    files+=[E/(k+'.py') for k in 't1097_returns t1098_data t1095_gate_v2 t1095_gate_cold_v2 t1091_r1_exporter t1093_gpu t1098_fit t965_policy t1133_history t1096_cold'.split()]
    files+=[D/(k+'.md') for k in 'T1097_RETURNS_PROTOCOL T1098_GATE_REPORT T1139_WINDOWS_REPORT T1139_WINDOWS_PROTOCOL T1091_MIN_REV1_PROTOCOL T1113_ACTOR_DECISION T1133_HISTORY_PROTOCOL T1139_FIGURE_CONTINUATION'.split()]
    files+=[E.parent/'retention_memory/resource_isolation.py',E.parent/'night_20261130_1201/stage1130_resources.py',W/'REGISTRATION.json',W/'INDEPENDENT.json',W/'SUFFIX_INDEPENDENT.json']
    for f in files:
        check(g);k=rel(f);h=x.sha(f);assert {book[k] for book in books if k in book}=={h},k
        pins[k]=h
    for f in [P,E/'t1140_io.py',E/'t1140_rear.py',E/'t1140_audit.py']:pins[rel(f)]=x.sha(f)
    verify(pins,g);check(g);O.mkdir()
    x.write(REG,dict(pins=pins,paths=paths,train=train,actor=reg['actor_sha'],prior_status=x.sha(STATUS),retired_predecessors=sorted(ids),
        split='T1097 seen TRAIN only',k=5,window=300,lead=100,limit=900,gap_m=.05,tie=1e-10,
        limits=dict(episodes=648,ticks=583200,frames=5832,windows=2592,pairs=2592,speed_pairs=360,seconds_per_route=210,seal_s=120,bytes=24*2**20),
        gates='every rear event timely, complete separately, all discordant ordered, direct joint-safe alternative, speed 32/32 and control 8/8',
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
            x.write((O if O.exists() else D)/('T1140_FAIL_'+str(time.time_ns())+'.json'),dict(trace=traceback.format_exc(),phase=fn.__name__,**x.identity(),**BASE))
            raise
if __name__=='__main__':run(register)
