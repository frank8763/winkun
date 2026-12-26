"""Run the signed original audit unchanged with the acquisition imports already bound."""
import t915_record_review as old
import t915_pair as p
from t915_pair import sys,os,np,Path,fcntl,ExitStack,read,write,base,core,fixed,leases,ds,patch,time,traceback
from t905_panel import receipt,check_receipt
HERE=Path(__file__).resolve()
D=p.OUT/'cold_archive'
DOC=base.DOC/'T915_COLD_ARCHIVE.md'
A=base.DOC/'T915_COLD_ARCHIVE_AUTHORIZATION.json'
def main():
    p.guard()
    d=read(p.AUTH);leases.verify_inputs(d)
    leases.verify_inputs(read(old.A))
    for folder in (ds.OUT,ds.BUILD,ds.src.ROOT):check_receipt(folder/'LOCAL_READBACK.json')
    for name in ['audit','record_review']:
        start=read(p.OUT/name/'START.json')
        assert fixed.base.service.startticks(start['pid'])!=start['ticks']
        assert read(p.OUT/name/'FAILED.json')['steps']==0
    rows=p.end('measure')
    assert sum(i['steps'] for i in rows.values())==622304 and sum(i['decisions'] for i in rows.values())==6226
    deps=[p.AUTH,p.PROTO,p.HERE,old.diag.A,old.diag.HERE,old.diag.DOC,old.A,old.DOC,old.HERE,HERE,DOC]
    if sys.argv[1]=='close':
        leases.verify_inputs(read(A))
        result=p.end(D.name)
        assert result['state']=='AUDIT_PASS' and result['steps']==622304 and result['commands']==6226
        receipt([*deps,A,*sorted(f for f in p.OUT.rglob('*') if f.is_file())],p.OUT/'LOCAL_READBACK.json')
        print(result['state'],result['steps'],result['commands'])
        return
    deps+=sorted(f for f in p.OUT.rglob('*') if f.is_file())
    write(A,dict(inputs={base.pin(f):fixed.sha(f) for f in deps},steps=0,cap=6226,seconds=240,wait=150))
    D.mkdir()
    write(D/'START.json',dict(pid=os.getpid(),ticks=fixed.base.service.startticks(os.getpid()),auth=fixed.sha(p.AUTH),extra=fixed.sha(A)))
    try:
        with ExitStack() as stack:
            L,N,model,mj=p.start_native(stack,D,True)
            assert all(getattr(mj,n) is base.core.forbid for n in ('mj_step','mj_step1','mj_step2'))
            import t786_contract as C
            def reuse(stack,cpu):
                assert cpu==14 and os.sched_getaffinity(0)=={14}
                return C,L,N,None
            with patch.object(core.rr,'live_bind',reuse),patch.object(ds,'setup',lambda:(None,model,L.torch)):
                result=p.audit(D,d)
            assert result['rows']==rows and result['state']=='AUDIT_PASS'
            result.update(commands=sum(i['decisions'] for i in rows.values()),new_steps=0)
        p.guard()
        write(D/'RESULT.json',result)
        write(D/'END.json',dict(state='PASS',wait=p.wait,elapsed=time.monotonic()-p.start))
    except BaseException:
        write(D/'FAILED.json',dict(error=traceback.format_exc(),steps=0))
        raise
if __name__=='__main__':
    import signal
    signal.alarm(240)
    original=p.guard
    def guard(*args,**kwargs):
        assert p.wait<=150 and time.monotonic()-p.start<240
        original(*args,**kwargs)
    def limited_sleep(secs):
        assert p.wait<150
        sleep(secs)
    sleep=time.sleep
    with patch.object(time,'sleep',limited_sleep),patch.object(p,'guard',guard):
        guard()
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            main()
