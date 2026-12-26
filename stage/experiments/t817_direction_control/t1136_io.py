"""T1136 frozen provenance and process isolation. No distance or matching functions."""
from contextlib import ExitStack
from pathlib import Path
import fcntl,subprocess,sys,traceback,time
import t1091_r1_exporter as x
R,D,E=x.RUNS,x.DOC,x.HERE
O=R/'t1136_handoff'
V=R/'t1135_velocity'
H=R/'t1130_turn'
S=R/'t1098_readout/preflight'
FOLDERS=['t1109_fork','t1110_natural','t1111_early','t1124_two','t1130_turn']
STATUS=x.ROOT/'stage/docs/RESEARCH_STATUS.md'
REG=O/'REGISTRATION.json'
BASE=dict(actor_gate='NO-GO',physics=0,static_forward=0,policy_queries=0,new_layouts=0,**x.BASE)
def rel(p):return str(p.relative_to(x.ROOT))
def retired(d):
    q=Path('/proc',str(d['pid']),'stat')
    assert not q.exists() or int(q.read_text().rsplit(')',1)[1].split()[19])!=d['ticks']
def check(g):
    g.check()
    assert not (O/'STOP').exists() and not list(O.glob('*FAIL*')) and not list(D.glob('T1136_FAIL*'))
def verify(pins,g):
    for k,h in pins.items():
        check(g)
        p=x.ROOT/k
        assert p.resolve().is_relative_to(x.ROOT) and x.sha(p)==h,k

def register(g,stack):
    from t1091_r1_cold import check_units
    assert not list(R.glob('t1136*')) and not list(D.glob('T1136_FAIL*'))
    assert x.sha(STATUS)==x.read(V/'LOCAL_READBACK.json')['status_after']=='3949aedac1d6dd938504433beb51a3552021746a214a1b7c285aff5707e276eb'
    for j in [*range(8,16),*range(24,32)]:
        assert Path(f'/sys/devices/system/cpu/cpu{j}/topology/thread_siblings_list').read_text().strip()==f'{j%16},{j%16+16}'
    trusted={V:'985580fa93175265e96e948de82e8f800b351cc949a2515a5a08dfb0503f936c',
        H:'abe4d75c516f1fd29a22e9a15bf50ce2c9ef6e96fb0266f6d6f5388f7f3c8e52',
        R/'t1127_mirror':'b7e1045463c4ddabe46bc6713aa38ad1b6e8c7f54d7efcc5d47ca50678a308c0',
        R/'t1124_two':'d9937f32c4e7e8a8c2bd88138cb7cbe404795c5bbc44a0d0494cb7bed91e2d10',
        R/'t1110_natural/analysis':'821d4700b093594fa769899d4dacf8ee5e1410a03000dcc0d7b00ac4d43914dc',
        R/'t1111_early/analysis':'6fb445af2446ee38e2bb0258a01234ccf640536fdd9a6403b96017498e4f05e0',
        S.parent:'d1db2e247e4bd68974de390cfee821849b33de872583d661979a56e286c86a09'}
    ids=set();roots=set();external=set();books=[]
    def old(obj):
        pair=(obj['pid'],obj['ticks']);retired(obj);ids.add(pair)
    for p,b in trusted.items():
        ack=p/'RECEIPT.sha256';f=p/'LOCAL_READBACK.json';file=p/'SHA256.txt'
        if ack.exists():
            assert x.sha(ack)==b
            subprocess.run(['sha256sum','--quiet','-c',str(ack)],cwd=x.ROOT,check=True)
            roots.add(ack)
        else:assert x.sha(f)==b
        v=x.read(f);assert v['sha256_list']==x.sha(file)
        if 'pid' in v:old(v)
        for pid,t in v.get('retired',v.get('retired_pid_startticks',[])):old(dict(pid=pid,ticks=t))
        roots.update([file,f]);books.append({s[66:]:s[:64] for s in file.read_text().splitlines()})
    assert x.read(V/'INDEPENDENT.json')['gates']==dict(improve=False,post=True,pre=False,strict=False)
    assert x.read(S/'INDEPENDENT.json')['status']=='PASS'
    assert x.sha(S/'support_contract.json')=='290d3bea631135930b8a6d017b57efe7efb6ba50b9e168e18bee4a5ba5495d49'
    assert x.sha(S/'manifest.jsonl')=='6e99e5b334f1b583d973c13f4ff5ebfbd0650f5d33825da55941c1a489f2f07a'
    assert x.read(R/'t1127_mirror/INDEPENDENT.json')['status']=='PASS_INDEPENDENT_RECONSTRUCTION'
    external.update([S/'manifest.jsonl',S/'support_contract.json',S/'INDEPENDENT.json',R/'t1127_mirror/INDEPENDENT.json',
        V/'INDEPENDENT.json',V/'REGISTRATION.json',V/'RESULT.json',R/'t1134_projection/T1134_FAIL_1797602966652701812.json',
        E.parent/'retention_memory/resource_isolation.py',E.parent/'night_20261130_1201/stage1130_resources.py'])
    external.update(E/(s+'.py') for s in FOLDERS+'t1091_r1_cold t1091_r1_exporter t1098_data t1093_gpu t1098_fit t965_policy t1102_packet t1127_independent t1127_mirror'.split())
    external.update(D/(s+'.md') for s in 'T1091_MIN_REV1_PROTOCOL T1113_ACTOR_DECISION T1109_FORK_PROTOCOL T1110_NATURAL_PROTOCOL T1111_EARLY_PROTOCOL T1124_TWO_PROTOCOL T1127_MIRROR_REPORT T1130_TURN_PROTOCOL T1130_TURN_REPORT T1132_POSE_ERROR_REPORT T1135_VELOCITY_PROTOCOL T1135_VELOCITY_REPORT'.split())
    originals=x.read(R/FOLDERS[0]/'REGISTRATION.json')['cards'];cards=x.read(H/'REGISTRATION.json')['cards']
    assert len(cards)==64 and len(originals)==32 and all(cards[k+'_O']==v for k,v in originals.items())
    assert len({v['layout'] for v in cards.values()})==8 and all(x.partition(v['layout'])==v['split']=='TRAIN' for v in cards.values())
    key='851888b5d0ea558f09f7575a4ce032de5c8906a3a9170e8e45e8725a0826dbd9'
    inventory=[]
    for sub,count in zip(FOLDERS,[160,160,160,64,128]):
        p=R/sub;a=x.read(p/'REGISTRATION.json')
        assert a['cards']==(cards if p==H else originals) and a['actor_sha']==key
        assert x.read(p/'cold/RESULT.json')['status']=='PASS'
        assert x.read(p/'analysis/INDEPENDENT.json')['status']==('PASS_CONTINUED_AGGREGATION' if p==H else 'PASS_RECOMPUTATION')
        assert check_units(x.read(p/'FIELD_UNIT_MAP.json')).shape==(2,120)
        external.update(p/(s+'.json') for s in ['REGISTRATION','FIELD_UNIT_MAP','cold/RESULT','analysis/RESULT','analysis/INDEPENDENT'])
        for name in ['RESULT','INDEPENDENT']:old(x.read(p/('analysis/'+name+'.json')))
        starts=list((p/'physical').glob('slot*/START.json'));assert len(starts)==16
        for f in starts:old(x.read(f));external.add(f)
        ds=sorted((p/'physical').glob('slot*/*/decisions.jsonl'))
        assert len(ds)==count and len({q.parent.name for q in ds})==count
        for f in ds:
            c=f.with_name('ticks.jsonl.gz');external.update([f,c]);inventory.append(rel(f))
    assert len(set(inventory))==672
    assert set(inventory)=={rel(f) for f in R.glob('t11*/physical/slot*/T1109-*/decisions.jsonl')}
    targets={k:f for k,f in x.read(V/'REGISTRATION.json')['decisions'].items() if k.endswith((':L',':R'))}
    assert set(targets)=={a+':'+b for a in cards for b in 'LR'} and set(targets.values())<=set(inventory)
    assert len(set(targets.values()))==128
    own={D/'T1136_HANDOFF_PROTOCOL.md',E/'t1136_io.py',E/'t1136_support.py',E/'t1136_independent.py'}
    pins={}
    for f in sorted(external|roots|own):
        check(g);k=rel(f);h=x.sha(f);prior={a[k] for a in books if k in a}
        assert prior=={h} or (not prior and f in roots|own),(k,prior)
        pins[k]=h
    O.mkdir()
    x.write(REG,dict(pins=pins,inventory=inventory,targets=targets,actor_sha=key,prior_status=x.sha(STATUS),prior_exits=len(ids),
        split='8 seen T1109 TRAIN families, O and M paired',radius=.0618029965255788,drive=.76,step=600,decision=6,
        gate='All 128 original and candidate commands in original radius. Any outside stops entire proposal. No alternative amplitude or subset.',
        segment='diagnostic only',cap=dict(seconds=210,seal_seconds=120,bytes=16*2**20,frames=4704,tick_hash_lines=403200,
            files_paired=672,manifest_rows=4437,support_points=677,targets=128,distances=677*677+256*677,intersections=128*677),
        resources=g.stats(),**BASE,**x.identity()))
    print('registered',len(pins),len(ids),x.sha(REG))
def run(func):
    with x.locked(),ExitStack() as stack:
        lock=stack.enter_context((R.parent/'.stage_native_exclusive.lock').open('rb'))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running,activating','--no-legend'],text=True).strip()
        assert not (O/'RECEIPT.sha256').exists()
        g=x.Guard();check(g)
        if func is register:assert not O.exists()
        else:assert REG.exists()
        try:func(g,stack)
        except BaseException:
            x.write((O if O.exists() else D)/f'T1136_FAIL_{time.time_ns()}.json',dict(phase=func.__name__,trace=traceback.format_exc(),**BASE,**x.identity()))
            raise
if __name__=='__main__':
    assert sys.argv[1:]==['register']
    run(register)
