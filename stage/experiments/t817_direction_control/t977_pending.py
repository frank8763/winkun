"""Continue the unissued slots, leaving the OOM evidence and reset proofs in place."""
import fcntl,sys,traceback,shutil,subprocess
from pathlib import Path
import t977_breach as trial
from t977_breach import engine,cal,read,write,t,fixed,AUTH,OUT,leases,smt,base
HERE=Path(__file__).resolve()
PENDING=OUT/'pending'
PIN=PENDING/'HANDOFF.json'
DOC=base.DOC/'T977_BREACH_HANDOFF.md'
CHAIN=HERE.with_name('t977_pending.sh')
def boot(commit):
    assert fixed.sha(AUTH)=='f35705bb0f0fff6a9cd9c2db722868803b41f7eda9c02e3fa92cd254fb91a2c6'
    assert not PENDING.exists() and not (OUT/'STOP').exists()
    assert fixed.base.service.startticks(956061)!='37544404'
    assert subprocess.check_output(['systemctl','--user','show','stage-t977-breach','-P','Result'],text=True).strip()=='oom-kill'
    assert int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])>=18*2**20
    assert not leases.resource_sample()[1];cal.resource();smt.topology()
    leases.verify_inputs(read(AUTH))
    assert engine.end('zero')==engine.end('verify') and len(engine.end('zero'))==128
    m=OUT/'measure'
    assert len(list(m.glob('slot*/START.json')))==16
    assert not any(q.name.isdigit() or q.name in ('ATTEMPT.json','steps.u8','physics.f64','trace.npz','DONE.json') for q in m.rglob('*'))
    for f in OUT.rglob('START.json'):
        x=read(f);assert x['auth']==fixed.sha(AUTH) and fixed.base.service.startticks(x['pid'])!=str(x['ticks'])
    files=[AUTH,DOC,HERE,CHAIN,*sorted(q for q in OUT.rglob('*') if q.is_file())]
    if commit:
        PENDING.mkdir();t.receipt(files,PIN)
        for role in ('zero','verify'):
            (PENDING/role).mkdir()
            for name in ('START','END','RESULT'):
                src=OUT/role/(name+'.json');dst=PENDING/role/src.name
                shutil.copyfile(src,dst);assert fixed.sha(src)==fixed.sha(dst)
        print('HANDOFF',fixed.sha(PIN),flush=True)
    print('UNISSUED',512,len(files),flush=True)
def redirect():
    for mod in (engine,engine.pilot,engine.w,engine.legacy,engine.oldrun):mod.OUT=PENDING
    engine.HERE=HERE;engine.CHAIN=CHAIN
if __name__=='__main__':
    assert __debug__
    role=sys.argv[1]
    if role=='worker':
        redirect();smt.worker(sys.argv[2],int(sys.argv[3]),engine.native)
    else:
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if role in ('boot','check'):boot(role=='boot')
            else:
                assert role in engine.ROLES[2:] and not (PENDING/role).exists()
                assert not list(PENDING.rglob('FAIL*')) and not (PENDING/'LOCAL_READBACK.json').exists()
                t.check_receipt(PIN);redirect()
                try:engine.run(role)
                except BaseException:
                    write(PENDING/('FAILURE_'+role+'.json'),dict(error=traceback.format_exc()))
                    raise
