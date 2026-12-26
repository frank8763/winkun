"""Final evidence check. No new simulator calls, predictions or policy updates."""
from t969_report import q, R,D,raw,out,read,fcntl,Path,checked
import re,struct,sys,os
E=Path(__file__).resolve().parent

def verify():
    files=[D/name for name in ('T969_SCALE_NOTE.md','T969_SCALE_PROTOCOL.md','T969_SCALE_AUTHORIZATION.json',
        'T969_SCALE_SOURCES.md','T969_METHODS_EN.md','PAIRED_COST_GRADIENT_DRAFT.md','T969_SCALE_RESULTS.md',
        'T969_RETENTION.png','T969_MARGINS.png','T969_TRAJECTORY.png','NEXT_AFTER_T969.md')]
    files+=[E/name for name in ('t969_report.py','t969_graphs.py','t969_results.py','t969_seal.py',
        't969_scale.py','t969_analysis.py','t969_chain.sh','paired_cost_gradient.py','test_paired_cost_gradient.py','t962_manuscript.py')]
    files+=[E/'t969_prefix_check.py',out/'PREFIX_AUDIT.json',out/'CHECK.json',out/'ALGEBRA_TESTS.txt',raw/'audit/RESULT.json',raw/'predict/GPU.json',
            raw/'review/RESULT.json',raw/'LOCAL_READBACK.json',raw/'measure/SAMPLING.json',raw/'measure/END.json']
    import t969_prefix_check, t969_results
    assert read(out/'PREFIX_AUDIT.json')==t969_prefix_check.audit()
    assert (D/'T969_SCALE_RESULTS.md').read_text()==t969_results.generate()
    assert read(out/'CHECK.json')==checked()
    assert (out/'ALGEBRA_TESTS.txt').read_text().strip().endswith('OK')
    for f in files:
        assert f.is_file() and f.stat().st_size>0 and f.resolve().is_relative_to(q.fixed.ROOT)
        if f.suffix=='.png':
            data=f.read_bytes()
            assert data[:8]==b'\x89PNG\r\n\x1a\n' and struct.unpack('>II',data[16:24])[0]==2520
        if f.suffix=='.md':
            for href in re.findall(r'\]\(([^)\n]+)\)',f.read_text()):
                if href.startswith(('https://','http://','#')):continue
                target=(f.parent/href.split('#')[0]).resolve()
                if target==out/'LOCAL_READBACK.json':continue
                assert target.is_file(),(f,href)
    assert len(set(files))==len(files)
    new_bytes=sum(f.stat().st_size for f in raw.rglob('*') if f.is_file())
    new_bytes+=sum(f.stat().st_size for f in files if not f.is_relative_to(raw))
    assert new_bytes+1024*1024<2**30
    q.t.receipt(files,out/'LOCAL_READBACK.json')
    q.t.check_receipt(out/'LOCAL_READBACK.json')
    print('LOCAL_READBACK',len(files),'accounted_bytes',new_bytes,'remote',False)

if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);q.cal.resource()
        verify()
