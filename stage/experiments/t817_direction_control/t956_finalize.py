"""No new physics, learning, test, or replay under altered policy weights."""
import fcntl,sys
from pathlib import Path
import t956_trial as m
import t956_recheck as check
from t956_trial import OUT,DOC,AUTH,fixed,l,guard,end,read,write,t,base,leases
LOCK=DOC/'T956_AUDIT_AUTHORIZATION.json'
NOTES=DOC/'T956_AUDIT_RECOVERY.md'
RES=DOC/'T956_RESOURCE_AUTHORIZATION.json'
FILES=[NOTES,AUTH,RES,m.HERE.with_name('t956_finish.sh'),Path(__file__).resolve(),Path(check.__file__),m.HERE.with_name('t956_resume.sh'),
       DOC/'T956_RESOURCE_RECOVERY.md',fixed.ROOT/'stage/experiments/t786_ppo_retention_baseline/t786_learner.py']
def run(role):
    guard();m.cal.resource()
    d=read(AUTH);leases.verify_inputs(d);leases.verify_inputs(read(RES))
    assert not (OUT/'test').exists() and not end('fit')['feasible'] and not end('fit')['actor_updates']
    assert len(end('train'))==112 and end('fit')['physics']==611827
    assert 'np.array_equal(original,z' in read(OUT/'audit/FAILED.json')['error']
    assert m.exited(OUT,AUTH)>=38
    if role=='prepare':
        assert not (OUT/'audit_recovery').exists() and not LOCK.exists()
        files=[*FILES,*sorted(p for p in OUT.rglob('*') if p.is_file())]
        write(LOCK,dict(inputs={base.pin(f):fixed.sha(f) for f in files},physics=0,updates=0,rows=112,
                        roles=['audit_recovery','readback'],seconds=900,stamp=m.cal.resource()))
        print('AUDIT LOCK',fixed.sha(LOCK),len(files),flush=True);return
    leases.verify_inputs(read(LOCK))
    if role=='audit':
        work=OUT/'audit_recovery'
        result=l.record(work,lambda:check.offline(m,work,d,'audit'))
        print('COLD',result['state'],result['physics'],result['decision_replays'],flush=True);return
    assert role=='close'
    a=end('audit_recovery')
    assert a['state']=='AUDIT_PASS' and not a['missing'] and not a['eligible']
    assert a['physics']==611827 and a['fit']==end('fit') and len(a['train'])==112 and not a['test']
    assert sum(r['arm']=='ref' and 'max_cast_delta' in r for r in a['train'])==16
    files=list(dict.fromkeys([LOCK,*FILES,*m.files(),*sorted(p for p in OUT.rglob('*') if p.is_file())]))
    assert sum(p.stat().st_size for p in files)<d['max_bytes']-2**20
    t.receipt(files,OUT/'LOCAL_READBACK.json')
    print('READBACK',len(files),a['eligible'],flush=True)
if __name__=='__main__':
    assert __debug__
    with (fixed.RUNS/'.stage_writer.lock').open('rb') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(sys.argv[1])
