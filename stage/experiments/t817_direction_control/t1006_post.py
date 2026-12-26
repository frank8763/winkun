"""Independent readback after pending service exits. Keep both process lineages."""
import fcntl
import t1006_readback as rb
import t1006_pending as p
from t1006_pending import R,OUT,AUTH,META,PIN,HERE,POST,CHAIN,DOC,EXPECTED,read,write,t,fixed,plan,v
def check_ready():
    d=p.check();p.retire(d['service_pid'],d['service_ticks'])
    p.redirect();rb.OUT=OUT;rb.EXPECTED=EXPECTED
    rb.retired_service=lambda:(d['service_pid'],d['service_ticks'])
    assert d['original_bytes']+sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())<=960*2**20
    return d
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not rb.REPORT.exists() and not v.cal.resource()['overlap']
        d=check_ready();data=rb.verify()
        data.update(interrupted=[30073,'565474'],unissued_at_interruption=576,origin_sha=fixed.sha(META))
        rb.REPORT.mkdir()
        write(rb.REPORT/'DETAIL.json',data)
        t.receipt([POST,HERE,CHAIN,DOC,META,PIN,rb.Path(rb.__file__),rb.Path(plan.check.__file__),OUT/'LOCAL_READBACK.json',
                   rb.REPORT/'DETAIL.json',OUT/'audit/RESULT.json',OUT/'score/RESULT.json',AUTH,v.PROTO,v.SOURCES,
                   rb.D/'T998_RATE_PROTOCOL.md',rb.E/'t1006_trial.py',rb.E/'t992_trial.py'],rb.REPORT/'LOCAL_READBACK.json')
        print(data['state'],data['eligible'],data['totals'],data['gpu'],flush=True)
