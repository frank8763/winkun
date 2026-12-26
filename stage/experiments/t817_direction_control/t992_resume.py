"""Resume the unmeasured T992 block. Redirect the unmodified harness to fresh paths."""
from pathlib import Path
import fcntl,os,sys,traceback,runpy,time
import t992_trial as v
from t992_trial import fixed,base,read,write,workers,plan
HERE=Path(__file__).resolve()
FIRST,ORIG=v.AUTH,v.OUT
OUT=fixed.RUNS/'t992_recovery'
AUTH=base.DOC/'T992_CROSS_RECOVERY_AUTHORIZATION.json'
FIX=base.DOC/'T992_CROSS_RECOVERY.md'
for module in (v,v.pilot,v.w,v.legacy,v.oldrun):
    module.AUTH=AUTH;module.OUT=OUT
plan.OUT=plan.codec.OUT=OUT
v.HERE=HERE
v.CHAIN=HERE.with_name('t992_resume.sh')

def registration(dry):
    assert not OUT.exists() and not AUTH.exists() and not (fixed.RUNS/'t993_edge').exists()
    assert fixed.sha(FIRST)=='c64c44b4c78e6329856b6461089a10666453e0d99f2ac61fa1639426ecc1b602'
    d=read(FIRST)
    assert d['cards']==v.cards() and d['slots']==plan.BINS and d['roles']==v.ROLES
    assert d['maximum']==4838400 and d['optimizer_steps']==0
    assert fixed.base.service.startticks(d['service_pid'])!=d['service_ticks']
    st=read(ORIG/'zero/START.json')
    assert st['auth']==fixed.sha(FIRST) and fixed.base.service.startticks(st['pid'])!=st['ticks']
    assert read(ORIG/'zero/FAILED.json')['recorded_steps']==0
    assert 'assert wait<1200' in read(ORIG/'FAILURE_zero.json')['error']
    assert not any(list(ORIG.rglob(pattern)) for pattern in ['steps.u8','RESULT.json','DONE.json','physics.f64*'])
    att=list(ORIG.rglob('ATTEMPT.json'))
    assert len(att)==111 and all(read(f)['cap']==0 for f in att)
    assert plan.synthetic() and workers.topology()==v.smt.topology()
    for f in [FIRST,FIX,HERE,v.CHAIN,HERE.with_name('t993_resume.sh'),*sorted(p for p in ORIG.rglob('*') if p.is_file())]:
        d['inputs'][base.pin(f)]=fixed.sha(f)
    d.update(recovery=dict(failed_zero_attempts=111,valid_certificates=0,physics=0,updates=0,
                          original_sha=fixed.sha(FIRST),prior_pid=d['service_pid'],prior_ticks=d['service_ticks']))
    v.leases.verify_inputs(d)
    d['resource']=v.cal.resource()
    assert not d['resource']['overlap'] and workers._resources()[0]==workers.CORES
    if not dry:
        pid=int(os.environ['STAGE_SERVICE_PID'])
        d.update(service_pid=pid,service_ticks=fixed.base.service.startticks(pid))
        write(AUTH,d);OUT.mkdir()
    print('READY' if dry else 'REGISTERED',len(d['inputs']),d['min_gap'],None if dry else fixed.sha(AUTH),flush=True)
v.register=registration

def ready():
    assert not AUTH.exists() and not OUT.exists()
    start=time.monotonic();since=None
    while time.monotonic()-start<1800:
        now=time.monotonic()
        if workers._resources()[0]==workers.CORES and workers.available_gib()>=10:
            if since is None:since=now
            if now-since>=45:
                print('clean lease observed',now-since,'seconds',flush=True);return
        else:since=None
        time.sleep(1.)
    raise TimeoutError('no stable Stage CPU window')

if __name__=='__main__':
    assert __debug__
    role=sys.argv[1]
    if role=='ready':ready()
    elif role=='worker':workers.worker(sys.argv[2],int(sys.argv[3]),v.assigned)
    elif role in ('readback','predict'):
        sys.argv.pop(1)
        runpy.run_module('t992_readback' if role=='readback' else 't993_trial',run_name='__main__')
    else:
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert role in ['dry','prepare',*v.ROLES]
            assert not (OUT/role).exists() and not (OUT/'LOCAL_READBACK.json').exists()
            assert not list(OUT.rglob('FAIL*')) and not (OUT/'STOP').exists()
            try:v.run(role)
            except BaseException:
                if OUT.is_dir():write(OUT/('FAILURE_'+role+'.json'),dict(error=traceback.format_exc()))
                raise
