"""Verify local source and result ledgers before closing T972."""
from t971_report import R,D,E,read,cal,t,fcntl,fixed,leases,verify,out
from t972_breakdown import raw,inspect_heads
import re,struct
def seal():
    assert fixed.base.service.startticks(906726)!='36656403'
    auth=D/'T972_FINITE_AUTHORIZATION.json'
    assert fixed.sha(auth)=='8f3c307f8ed0b31aff00816d3172109a40ebef5c2e08a8aafc596c04959d4e5e'
    leases.verify_inputs(read(auth));t.check_receipt(raw/'LOCAL_READBACK.json')
    v=verify();assert v==read(out/'CHECK.json')
    assert inspect_heads(v['rows'],v['hits'])==read(raw/'BREAKDOWN.json')
    starts=[read(p) for p in raw.rglob('START.json')]
    assert len(starts)==3 and not list(raw.rglob('FAIL*'))
    for a in starts:assert a['auth']==fixed.sha(auth) and fixed.base.service.startticks(a['pid'])!=a['ticks']
    files=[E/a for a in ('t972_seal.py','t972_graphs.py','t962_manuscript.py','t972_learning.py','t972_finite.py','t972_breakdown.py','test_t972_finite.py','t972_chain.sh')]
    files+=[D/a for a in ('T972_FINITE_SOURCES.md','T972_FINITE_PROTOCOL.md','T972_FINITE_RESULTS.md','NEXT_AFTER_T972.md','T972_RETENTION.png','T972_FINITE_AUTHORIZATION.json')]
    files+=[raw/a for a in ('LOCAL_READBACK.json','BREAKDOWN.json','review/RESULT.json','review/FINITE.json','predict/GPU.json')]+[out/'LOCAL_READBACK.json']
    dest=R/'t972_report'
    for p in files:
        assert p.is_file() and p.stat().st_size>0
        if p.suffix=='.md':
            for ref in re.findall(r'\]\(([^)\n]+)\)',p.read_text()):
                if ref.startswith(('https:','http:','#')):continue
                target=(p.parent/ref.split('#')[0]).resolve()
                assert target.is_file() or target==dest/'LOCAL_READBACK.json',(p,ref)
        if p.suffix=='.png':assert struct.unpack('>II',p.read_bytes()[16:24])==(2600,1540)
    size=sum(p.stat().st_size for p in set(files)|set(raw.rglob('*')) if p.is_file())
    assert size+2**20<64*2**20
    dest.mkdir();t.receipt(files,dest/'LOCAL_READBACK.json')
    print(len(files),size,fixed.sha(dest/'LOCAL_READBACK.json'))
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);cal.resource();seal()
