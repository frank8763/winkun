"""T1137 prelaunch. Authenticate archived controls and their supplied split."""
import sys,fcntl,subprocess,time,traceback
from pathlib import Path
import t1091_r1_exporter as x
import t1137_hold as t
import t1137_cold as c
import t1124_workers as w
R,D,E=x.RUNS,x.DOC,x.HERE
P=D/'T1137_HOLD_PROTOCOL.md'
def rel(p):return str(p.relative_to(x.ROOT))
def register(g):
    assert x.sha(P)=='ae028f1ecf32bfb2f6d96670320cf52783a60b0c3cd654b5de3c265fc4abf678'
    assert not t.O.exists() and not t.PRE.exists() and not list(R.glob('t1137*'))
    unit='stage-t1137-hold.service'
    assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running,activating','--no-legend'],text=True).strip()
    assert subprocess.check_output(['systemctl','--user','show',unit,'-p','LoadState','--value'],text=True).strip()=='not-found'
    for cpu in t.CPUS:assert Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list').read_text().strip()==f'{cpu%16},{cpu%16+16}'
    H=R/'t1130_turn';V=R/'t1135_velocity';F=R/'t1136_handoff'
    trusted={t.BASE:'988ec260673c67084e0c1947d254b15d6e61fc75123ea22b2951ffebfb5d7e17',
         H:'abe4d75c516f1fd29a22e9a15bf50ce2c9ef6e96fb0266f6d6f5388f7f3c8e52',
         V:'985580fa93175265e96e948de82e8f800b351cc949a2515a5a08dfb0503f936c',
         F:'f7889e5b94b264a5a55e1a7b40aa57a13b926a4f1063776167360df216c16928'}
    pins={};books={};ids=set()
    def add(p,h=None):
        g.check()
        k=rel(p);assert p.resolve().is_relative_to(x.ROOT) and p.is_file(),k
        val=x.sha(p)
        if h:assert val==h,k
        assert pins.setdefault(k,val)==val,k
    for d,h in trusted.items():
        add(d/'RECEIPT.sha256',h)
        for line in (d/'RECEIPT.sha256').read_text().splitlines():add(x.ROOT/line[66:],line[:64])
        v=x.read(d/'LOCAL_READBACK.json');add(d/'SHA256.txt',v['sha256_list'])
        books[d]={z[66:]:z[:64] for z in (d/'SHA256.txt').read_text().splitlines()}
        for pid,tick in v['retired']+[[v['pid'],v['ticks']]]:
            assert str(w.fixed.base.service.startticks(pid))!=str(tick)
            ids.add((pid,tick))
    status=x.sha(x.ROOT/'stage/docs/RESEARCH_STATUS.md')
    assert status==x.read(F/'LOCAL_READBACK.json')['status_after']=='7fd832feade5f73f38ccf4d37a81ebfbb597e8fb495c33bc4631a424a05f73c5'
    for d,names in [(F,'REGISTRATION FROZEN CASES RESULT INDEPENDENT'),(H,'REGISTRATION cold/RESULT analysis/CASES analysis/INDEPENDENT'),(V,'REGISTRATION INDEPENDENT')]:
        for n in names.split():
            p=d/(n+'.json');add(p,books[d][rel(p)])
    a=D/'T1130_TURN_AUTH.json';add(a,x.read(H/'SERVICE.json')['pre_sha'])
    for k,h in x.read(a)['pins'].items():add(x.ROOT/k,h)
    for p in [H/'AUDIT_FAIL_1797597758312152399.json',D/'T1130_TURN_CONTINUATION.md',D/'T1130_TURN_REPORT.md',D/'T1135_VELOCITY_REPORT.md',D/'T1136_HANDOFF_REPORT.md',E/'t1098_fit.py',E/'t1093_gpu.py']:
        assert any(b.get(rel(p))==x.sha(p) for b in books.values()),p
        add(p)
    for p in [P,Path(__file__).resolve(),E/'t1137_cold.py',E/'t1137_hold.py',E/'t1137_run.sh']:add(p)
    assert x.read(H/'analysis/INDEPENDENT.json')['status']=='PASS_CONTINUED_AGGREGATION'
    assert x.read(F/'INDEPENDENT.json')['status']=='PASS_RECONSTRUCTION' and all(x.read(F/'INDEPENDENT.json')['gates'].values())
    cards=t.design();assert cards==x.read(H/'REGISTRATION.json')['cards'] and len(t.partition()['TRAIN'])==8
    assert x.read(H/'REGISTRATION.json')['actor_sha']==x.read(F/'REGISTRATION.json')['actor_sha']==t.HASH
    paths=x.read(V/'REGISTRATION.json')['decisions'];targets=x.read(F/'FROZEN.json')['rows']
    assert set(paths)=={n+':'+b for n in cards for b in 'NLR'} and len(set(paths.values()))==192
    assert set(targets)=={n+':'+b for n in cards for b in 'LR'}
    for key,k in paths.items():
        for f in ['ticks.jsonl.gz','decisions.jsonl','DONE.json']:
            p=(x.ROOT/k).with_name(f);add(p,books[H][rel(p)])
        if key in targets:
            z=targets[key];assert z['path']==k and z['prefix'][0]==key[:-2]
            assert t.command(1,6,z['original'])==c.expected(2,6,z['original'])==dict(a=z['candidate'],source='hold_drive')
    for b in (1,2):
        for k in range(18):assert t.command(b,k,[.25,-.125])==c.expected(b,k,[.25,-.125])
    assert c.c.check_units(x.unit_map()).shape==(2,120)
    assert w.available_gib()>=10
    free,overlap=w._resources();assert 14 in free and not overlap,overlap
    assert not t.O.exists()
    x.write(t.PRE,dict(cards=cards,unit=unit,actor=t.HASH,cpu=list(t.CPUS),synthetic=t.synthetic(),
        pins=pins,registrar=x.identity(),prior_retired=sorted(ids),prior_status=status,arms=['L','R'],decision=6,drive=.76,
        roles=['zero','verify','physical','cold'],new_episodes=128,old_episodes=192,cap=230400,per_slot=14400,
        wall=7200,memory_GiB=16,bytes_limit=256*2**20,resources=g.stats(),**x.BASE))
    print('registration sealed',x.sha(t.PRE),len(pins),len(ids))
if __name__=='__main__':
    with x.locked(),(x.RUNS.parent/'.stage_native_exclusive.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not t.O.exists() and not t.PRE.exists()
        try:register(x.Guard())
        except BaseException:
            x.write(x.DOC/('T1137_PRECHECK_FAILED_'+str(time.time_ns())+'.json'),dict(trace=traceback.format_exc(),**x.identity(),**x.BASE))
            raise
