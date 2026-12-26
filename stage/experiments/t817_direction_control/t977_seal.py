"""Audit paired decisions, handoff and embedded links before sealing the report."""
import fcntl,re
from t977_report import E,R,D,raw,out,auth,read,cal,verify,t,fixed
from t977_tables import table
with (R/'.stage_writer.lock').open('rb') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);cal.resource()
    r=read(out/'CHECK.json');p=read(raw/'review/RESULT.json')
    assert r==verify() and not r['passed']
    assert fixed.sha(raw/'LOCAL_READBACK.json')=='ca52d5e86f64cbb5c8e9575b1d50933e65ed309dc4c03c72739a5199e8e9f4e7'
    assert len(r['added'])==17 and r['lost']==['P039b']
    assert r['physical']==dict(steps=878890,decisions=8949,contacts=288,stopped=96,clear=134,deadlines=224,arrivals=0,boundary=0,missing=0)
    assert all(len(r['unsafe_releases'][a])==2 and {v['key'] for v in r['unsafe_releases'][a]}=={'P054b'} for a in ('control','joint'))
    assert r['gain_ci']==[.25,.4489795918367347] and r['sampling']['overlap_samples']==0
    docs=sorted(D.glob('T977_BREACH*'))
    receipt=out/'LOCAL_READBACK.json'
    assert table(p) in (D/'T977_BREACH_RESULTS.md').read_text()
    files=set(docs+list(E.glob('t977_*'))+[out/'CHECK.json',raw/'HANDOFF.json',raw/'LOCAL_READBACK.json',E/'t962_manuscript.py'])
    for doc in docs:
        if doc.suffix!='.md':continue
        for link in re.findall(r'\]\(([^)\n]+)\)',doc.read_text()):
            if link.startswith(('http','#')):continue
            f=(doc.parent/link).resolve()
            if f!=receipt:files.add(f)
    assert all(f.is_file() and f.stat().st_size and f.resolve().is_relative_to(fixed.ROOT) for f in files)
    assert sum(f.stat().st_size for f in (set(raw.parent.rglob('*'))|files) if f.is_file())<304*2**20
    t.receipt(sorted(files),receipt);t.check_receipt(receipt)
    print(len(files),fixed.sha(receipt))
