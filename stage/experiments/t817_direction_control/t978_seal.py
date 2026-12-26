"""Post-exit evidence seal. Verify counts, raw inputs, figure, links and receipts."""
import re,struct,fcntl
from t978_evidence import OUT,AUTH,read,fixed,t,cal,TEST,E,R,D,REPORT,EXPECTED,s,timing
from t978_tables import counts,paired,side,cases

def seal():
    d=read(REPORT/'DETAIL.json');a=s.end('audit')
    assert not list(OUT.rglob('FAIL*')) and fixed.sha(AUTH)==EXPECTED
    assert fixed.base.service.startticks(961449)!='37599602'
    for f,pid,tick,cpu in d['procs']:
        assert fixed.base.service.startticks(pid)!=str(tick) and read(OUT/f)['cpu']==cpu
    s.leases.verify_inputs(read(AUTH))
    assert d['timing']==timing(s.end('fit'))
    assert a['state']=='AUDIT_PASS' and a['analysis']['passed']==d['passed'] and a['analysis']['gate']==d['gate']
    assert a['physics']==d['physical'] and a['decisions']==d['decisions'] and a['missing']==0
    assert d['frames']==d['physical']+192 and a['cold_discarded']==18
    for group in TEST:
        assert a['analysis']['total'][group]=={k:v for k,v in d['metrics'][group].items() if k!='by_side'}
    assert d['raw_sha']==fixed.sha(OUT/'LOCAL_READBACK.json')
    for receipt in (OUT/'LOCAL_READBACK.json',R/'t977_report/LOCAL_READBACK.json',R/'t977_breach/pending/LOCAL_READBACK.json',R/'t977_breach/pending/HANDOFF.json'):
        t.check_receipt(receipt)
    content=(D/'T978_POLICY_RESULTS.md').read_text()
    for fn in (counts,paired,side,cases):assert fn(d) in content
    assert struct.unpack('>II',(D/'T978_MATCHED.png').read_bytes()[16:24])==(2832,1588)
    docs=list(D.glob('T978_*'))
    files=set([*docs,*E.glob('t978_*'),E/'t965_policy.py',E/'t969_analysis.py',E/'t962_manuscript.py',
               OUT/'LOCAL_READBACK.json',REPORT/'DETAIL.json',R/'t977_report/LOCAL_READBACK.json'])
    files.update(OUT/k/'RESULT.json' for k in s.ROLES[:-1])
    files.update([OUT/r/'SAMPLING.json' for r in ('train','test')])
    receipt=REPORT/'LOCAL_READBACK.json'
    links=0
    for doc in docs:
        if doc.suffix!='.md':continue
        for link in re.findall(r'\]\(([^)\n]+)\)',doc.read_text()):
            if link.startswith(('http','#')):continue
            f=(doc.parent/link.split('#')[0]).resolve()
            if f!=receipt:files.add(f)
            links+=1
    for f in files:assert f.is_file() and f.stat().st_size and f.resolve().is_relative_to(fixed.ROOT),f
    total=sum(f.stat().st_size for f in set(OUT.rglob('*'))|files if f.is_file())
    assert total+2**20<704*2**20
    prior=sum(f.stat().st_size for r in ('t977_breach','t977_report') for f in (R/r).rglob('*') if f.is_file())
    assert total+prior+2**20<2**30
    t.receipt(sorted(files),receipt);t.check_receipt(receipt)
    print('SHA-256',fixed.sha(receipt),'files',len(files),'links',links,'bytes',total,prior)
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);cal.resource();seal()
