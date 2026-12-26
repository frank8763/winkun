"""T1006. One-time handoff of unissued physical slots only, zero-step proofs unchanged."""
import sys,os,shutil,fcntl,subprocess,traceback,json,time
from pathlib import Path
from unittest.mock import patch
import t1006_trial as a
from t1006_trial import v,read,write,workers,t,plan,fixed,D,R,AUTH,OUT as ORIGINAL
HERE=Path(__file__).resolve()
CHAIN=HERE.with_suffix('.sh')
POST=HERE.with_name('t1006_post.py')
DOC=D/'T1006_CLEARANCE_HANDOFF.md'
OUT=R/'t1006_pending'
PIN=OUT/'HANDOFF.json'
META=OUT/'ORIGIN.json'
EXPECTED='07bde0e2868c65ad8870c50caaa263a84f81fcd5697c2432bfa2466d4a1d6e7a'
deadline=565474/os.sysconf('SC_CLK_TCK')+18000
def retire(pid,ticks):
    assert fixed.base.service.startticks(pid)!=str(ticks)
def boot(commit):
    assert not OUT.exists() and not (R/'t1006_report').exists() and fixed.sha(AUTH)==EXPECTED
    assert not (D/'T1007_SPLIT_AUTHORIZATION.json').exists()
    assert set(p.name for p in ORIGINAL.iterdir())=={'zero','verify','center'}
    d=read(AUTH);assert (d['service_pid'],d['service_ticks'])==(30073,'565474')
    retire(30073,'565474')
    def show(unit,props):
        x=subprocess.check_output(['systemctl','--user','show',unit,*['-p'+k for k in props]],text=True)
        return dict(line.split('=',1) for line in x.splitlines())
    old=show('stage-t1006-clearance',['Result','MainPID','ExecMainPID','ExecMainStartTimestamp','ExecMainExitTimestamp','Slice','MemoryMax','AllowedCPUs','ActiveState'])
    assert old['Result']=='oom-kill' and old['MainPID']=='0' and old['ExecMainPID']=='30073'
    parent=show('stageovernight.slice',['MemoryMax'])
    assert not v.cal.resource()['overlap'] and workers._resources()[0]==workers.CORES
    assert workers.available_gib()>=18 and workers.topology()==v.smt.topology()
    v.leases.verify_inputs(d)
    assert v.end('zero')==v.end('verify') and len(v.end('zero'))==192
    center=ORIGINAL/'center'
    assert len(list(center.glob('slot*/START.json')))==16
    assert not any(q.name.isdigit() or q.name in ('ATTEMPT.json','DONE.json','steps.u8','physics.f64','geometry.npy','trace.npz') or q.suffix=='.z' for q in center.rglob('*'))
    starts={}
    for f in ORIGINAL.rglob('START.json'):
        x=read(f);retire(x['pid'],x['ticks']);assert x['auth']==EXPECTED
        starts[str(f.parent.relative_to(ORIGINAL))]=x
    assert len(starts)==19
    spawns=[j for j in map(json.loads,(center/'ISOLATION.jsonl').read_text().splitlines()) if j['event']=='spawn']
    assert len(spawns)==16 and sorted(i['slot'] for i in spawns)==list(range(16))
    for j in spawns:
        assert all(j[k]==starts['center/slot'+str(j['slot'])][k] for k in ('pid','ticks','cpu'))
    files=[AUTH,DOC,HERE,CHAIN,POST,Path(v.w.__file__),*sorted(p for p in ORIGINAL.rglob('*') if p.is_file())]
    assert time.monotonic()+1795<deadline
    if commit:
        pid=int(os.environ['STAGE_SERVICE_PID'])
        svc=show('stage-t1006-pending',['MainPID','MemoryMax','Slice','AllowedCPUs'])
        assert int(svc['MainPID'])==pid and int(svc['MemoryMax'])==14*2**30 and svc['Slice']=='stageclearance.slice'
        assert show('stageclearance.slice',['MemoryMax'])['MemoryMax']=='infinity'
        OUT.mkdir()
        write(META,dict(retired=old,parent=parent,retired_starts=starts,issued=0,physics=0,service=svc,
                        service_pid=pid,service_ticks=fixed.base.service.startticks(pid),deadline=deadline,
                        original_bytes=sum(f.stat().st_size for f in ORIGINAL.rglob('*') if f.is_file())))
        t.receipt(files+[META],PIN)
        for role in ['zero','verify']:
            (OUT/role).mkdir()
            for k in ('START','END','RESULT'):
                src=ORIGINAL/role/(k+'.json');dst=OUT/role/src.name
                shutil.copyfile(src,dst);assert fixed.sha(src)==fixed.sha(dst)
        print('PIN',fixed.sha(PIN),flush=True)
    print('UNISSUED',576,len(files),old,parent,flush=True)
def redirect():
    for module in (v,v.pilot,v.w,v.legacy,v.oldrun,plan,plan.codec):module.OUT=OUT
    v.HERE=HERE;v.CHAIN=CHAIN
def check():
    t.check_receipt(PIN);d=read(META);assert fixed.sha(AUTH)==EXPECTED
    retire(30073,'565474')
    assert all(fixed.sha(ORIGINAL/r/(k+'.json'))==fixed.sha(OUT/r/(k+'.json')) for r in ('zero','verify') for k in ('START','END','RESULT'))
    return d
if __name__=='__main__':
    assert __debug__
    role=sys.argv[1]
    if role=='worker':
        redirect();workers.worker(sys.argv[2],int(sys.argv[3]),v.assigned)
    else:
        with (R/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if role in ('boot','check'):boot(role=='boot')
            else:
                assert role in v.ROLES[2:] and not (OUT/role).exists() and not (OUT/'LOCAL_READBACK.json').exists()
                assert not list(OUT.rglob('FAIL*')) and not (OUT/'STOP').exists()
                d=check();assert d['service_pid']==int(os.environ['STAGE_SERVICE_PID'])
                assert fixed.base.service.startticks(d['service_pid'])==d['service_ticks'] and time.monotonic()<deadline
                redirect();batch=workers.batch_plan
                try:
                    with patch.object(workers,'batch_plan',lambda mem:batch(min(mem,14.))):v.run(role)
                except BaseException:
                    write(OUT/('FAILURE_'+role+'.json'),dict(error=traceback.format_exc()));raise
