"""Independent report readback after all components have been checked."""
from t970_report import R,D,E,read,out,raw,verify,cal,t,fcntl,fixed
from t970_results import generate
from t970_release import timing
import struct,re
def seal():
    assert verify()==read(out/'CHECK.json')
    assert read(out/'RELEASE.json')==timing()
    assert (D/'T970_EARLY_RESULTS.md').read_text()==generate()
    assert (out/'RANKING_TESTS.txt').read_text().strip().endswith('OK')
    files=[E/name for name in ('t970_early.py','t970_analysis.py','t970_chain.sh','t970_graphs.py','t970_report.py',
        't970_results.py','t970_release.py','t970_seal.py','feasible_action_ranking.py','test_feasible_action_ranking.py','t962_manuscript.py')]
    files+=[D/name for name in ('T970_EARLY_AUTHORIZATION.json','T970_EARLY_PROTOCOL.md','T970_EARLY_SOURCES.md',
        'T970_EARLY_RESULTS.md','T970_PAIRS.png','T970_TRAJECTORY.png','NEXT_AFTER_T970.md')]
    files+=[out/'CHECK.json',out/'RELEASE.json',out/'RANKING_TESTS.txt',raw/'audit/RESULT.json',
          raw/'confirm/RESULT.json',raw/'LOCAL_READBACK.json',raw/'measure/SAMPLING.json',raw/'measure/END.json']
    for f in files:
        assert f.is_file() and f.stat().st_size>0 and f.resolve().is_relative_to(fixed.ROOT)
        if f.suffix=='.png':
            b=f.read_bytes()
            assert b[:8]==b'\x89PNG\r\n\x1a\n' and struct.unpack('>II',b[16:24])[0]==2600
        if f.suffix=='.md':
            for href in re.findall(r'\]\(([^)\n]+)\)',f.read_text()):
                if href.startswith(('https://','http://','#')):continue
                target=(f.parent/href.split('#')[0]).resolve()
                if target==out/'LOCAL_READBACK.json':continue
                assert target.is_file(),(f,href)
    size=sum(f.stat().st_size for f in set(files)|set(raw.rglob('*')) if f.is_file())
    assert size+2**20<2**30
    t.receipt(files,out/'LOCAL_READBACK.json')
    t.check_receipt(out/'LOCAL_READBACK.json')
    print(len(files),size,fixed.sha(out/'LOCAL_READBACK.json'))
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);cal.resource();seal()
