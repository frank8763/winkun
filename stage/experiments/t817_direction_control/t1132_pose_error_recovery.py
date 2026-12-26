"""Input repair only. No trajectory decompression or numerical attribution here."""
import fcntl,json,math,subprocess,sys,time,traceback
from pathlib import Path
from collections import Counter
import t1091_r1_exporter as x
R=x.RUNS
H=R/'t1130_turn'
T=R/'t1131_clearance'
B=R/'t1132_pose_error'
O=R/'t1132_pose_error_recovery'
REG=O/'REGISTRATION.json'
FAIL=B/'T1132_FAIL_1797599981991784247.json'
BASE=dict(physics=0,policy_queries=0,actor_gate='NO-GO',**x.BASE)
def rel(p):return str(p.relative_to(x.ROOT))
def retired(z):
    f=Path('/proc',str(z['pid']),'stat')
    assert not f.exists() or int(f.read_text().rsplit(')',1)[1].split()[19])!=int(z['ticks'])
def guard(g):
    g.check()
    assert not (B/'STOP').exists() and not (O/'STOP').exists()
    assert time.monotonic()-g.start<120
def register(g):
    assert not O.exists() and set(R.glob('t1132*'))=={B}
    assert set(B.iterdir())=={B/'REGISTRATION.json',B/'START.json',FAIL}
    assert x.sha(B/'REGISTRATION.json')==x.read(B/'START.json')['reg']=='48f900b1831bb99bda37b1cbc281d7224ccb560846a3bbc61c45a19527b2d7c8'
    assert x.sha(x.HERE/'t1132_pose_error.py')=='e7b652a0615b1f23b81253efa406146d5a6c4638a55a9206e3231965f9ce509b'
    assert x.sha(x.DOC/'T1132_POSE_ERROR_PROTOCOL.md')=='5219d2db337b71e3099f7ffe7b7849fc7f51a2df9b143045125ff168f0ecaf9b'
    assert "KeyError: 'cards'" in x.read(FAIL)['trace']
    for p in [*B.iterdir(),T/'LOCAL_READBACK.json']:retired(x.read(p))
    for pid,tick in x.read(T/'LOCAL_READBACK.json')['retired']:retired(dict(pid=pid,ticks=tick))
    for i in range(8,16):assert Path(f'/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list').read_text().strip()==f'{i},{i+16}'
    for s in (T,H):
        subprocess.run(['sha256sum','--check','--quiet',str(s/'RECEIPT.sha256')],check=True,cwd=x.ROOT)
    def hashes(s):return {l.split('  ',1)[1]:l[:64] for l in (s/'SHA256.txt').read_text().splitlines()}
    a,b=hashes(T),hashes(H)
    assert len(a)==455 and len(b)==1140
    assert x.read(T/'LOCAL_READBACK.json')['decision']=='NO-GO'
    paths=x.read(T/'REGISTRATION.json')['paths']
    dec=x.read(T/'WHEEL_PLAN.json')['paths']
    assert len(paths)==len(set(paths.values()))==len(set(dec.values()))==192 and paths.keys()==dec.keys()
    assert all(k.count(':')==1 and k[-1] in 'NLR' and str(Path(v).with_name('decisions.jsonl'))==dec[k] for k,v in paths.items())
    files=[*B.iterdir(),T/'RECEIPT.sha256',T/'SHA256.txt',T/'LOCAL_READBACK.json',H/'RECEIPT.sha256',H/'SHA256.txt',H/'REGISTRATION.json',
        x.DOC/'T1132_POSE_ERROR_PROTOCOL.md',x.DOC/'T1132_POSE_ERROR_RECOVERY_PROTOCOL.md',x.HERE/'t1132_pose_error.py',Path(__file__).resolve(),
        x.HERE/'t1091_r1_exporter.py',x.HERE.parent/'retention_memory/resource_isolation.py',x.HERE.parent/'night_20261130_1201/stage1130_resources.py']
    files.extend(T/(n+'.json') for n in ['REGISTRATION','CASES','RESULT','INDEPENDENT','WHEEL_PLAN','WHEEL_CASES','WHEEL_RESULT','WHEEL_INDEPENDENT'])
    for file in [*paths.values(),*dec.values()]:
        assert a[file]==b[file]
        files.append(x.ROOT/file)
    pins={}
    for p in files:
        guard(g);h=x.sha(p);key=rel(p)
        if key in a:assert h==a[key]
        if key in b:assert h==b[key]
        pins[key]=h
    assert all(pins.get(k,x.sha(x.ROOT/k))==v for k,v in x.read(B/'REGISTRATION.json')['pins'].items())
    O.mkdir()
    x.write(REG,dict(task='T1132-R1-wiring',pins=pins,tracks=paths,decisions=dec,slots=384,seconds=120,bytes_limit=8*2**20,
            resources=g.stats(),**x.identity(),**BASE))
    print('registered',x.sha(REG))
def preflight(g):
    reg=x.read(REG);retired(reg)
    assert set(O.iterdir())=={REG}
    for k,h in reg['pins'].items():guard(g);assert x.sha(x.ROOT/k)==h,k
    cards=x.read(H/'REGISTRATION.json')['cards'];cases=x.read(T/'CASES.json')
    assert len(cards)==64 and {k+':'+a for k in cards for a in 'NLR'}==set(cases)==set(reg['tracks'])
    assert len(set(c['layout'] for c in cards.values()))==8 and all(c['split']==x.partition(c['layout'])=='TRAIN' for c in cards.values())
    x.write(O/'START.json',dict(reg=x.sha(REG),**x.identity(),**BASE))
    slots={};fn=union=0
    for k,c in cases.items():
        guard(g)
        with (x.ROOT/reg['decisions'][k]).open() as f:
            for _ in range(5):next(f)
            for j in [5,6]:
                z=json.loads(next(f));v=z['frame']
                assert z['k']==j and v['step']==100*j and abs(v['time']-.2*j)<1e-10
                assert len(v['qpos'])==20 and all(math.isfinite(w) for w in v['qpos'])
        for j in [0,1]:
            p=c['prediction'][j];e=c['first'][j];a=p['alarm']
            assert p['actual']==(e if e and e<=900 else None)
            t=p['actual'] or a or 900
            assert 601<=t<=900
            kind='event' if p['actual'] else 'alarm' if a else 'horizon'
            if t>c['steps']:
                assert p['label']=='censored'
                t=None;kind='excluded'
            if j and p['label']=='FN':
                assert kind=='event';fn+=1
            if j and c['prediction'][2]['label']=='FN':
                assert kind=='event' and p['label']=='FN';union+=1
            slots[k+':'+str(j)]=[kind,t,p['label']]
    assert len(slots)==384 and (fn,union)==(19,9)
    counts={str(j):dict(Counter(v[0] for k,v in slots.items() if k.endswith(':'+str(j)))) for j in [0,1]}
    guard(g)
    x.write(O/'PREFLIGHT.json',dict(status='PASS_INPUT_WIRING',reg=x.sha(REG),start=x.sha(O/'START.json'),tracks=192,
       frames=384,slots=slots,counts=counts,rear_fn=fn,union_fn=union,resources=g.stats(),**BASE,**x.identity()))
    print(counts,x.sha(O/'PREFLIGHT.json'))
if __name__=='__main__':
    with x.locked(),(R.parent/'.stage_native_exclusive.lock').open('rb') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running','--no-legend'],text=True).strip()
        g=x.Guard()
        try:
            {'register':register,'preflight':preflight}[sys.argv[1]](g)
        except BaseException:
            x.write((O if O.exists() else x.DOC)/f'T1132_R1_FAIL_{time.time_ns()}.json',dict(trace=traceback.format_exc(),**x.identity(),**BASE))
            raise
