"""Post-exit, post-render verification. No simulator or training."""
from t973_report import raw,out,R,D,E,read,t,cal,fcntl,fixed,verify,authfile
from t973_results import generate
import struct,re
def seal():
    checked=verify()
    assert checked==read(out/'CHECK.json')
    assert (D/'T973_MOTION_RESULTS.md').read_text()==generate()
    files=[E/n for n in ['t973_seal.py','t973_results.py','t973_motion.py','t973_graphs.py','t973_analysis.py','t973_report.py','t973_learning.py','t973_chain.sh','t962_manuscript.py']]
    files+=[D/n for n in ['T973_MOTION_RESULTS.md','T973_MOTION_PROTOCOL.md','T973_MOTION_SOURCES.md','T973_TRAJECTORY.png','STAGE_ACTION_METHOD_NOTE_20261215.md','NEXT_AFTER_T973.md']]
    files+=[raw/n for n in ['LOCAL_READBACK.json','audit/RESULT.json','confirm/RESULT.json','measure/END.json','measure/SAMPLING.json','review/RESULT.json']]
    files+=[authfile,out/'CHECK.json',D/'T973_P055B.png',E/'t973_failure_figure.py',raw/'score/RESULT.json']
    if read(raw/'review/RESULT.json')['fits']:files += [D/'T973_MOTION.png',raw/'predict/GPU.json']
    for f in files:
        assert f.is_file() and f.stat().st_size and f.resolve().is_relative_to(fixed.ROOT)
        if f.suffix=='.png':
            assert struct.unpack('>I',f.read_bytes()[16:20])[0]==2600
        if f.suffix=='.md':
            for ref in re.findall(r'\]\(([^)\n]+)\)',f.read_text()):
                if ref.startswith(('https:','http:','#')):continue
                dst=(f.parent/ref.split('#')[0]).resolve()
                assert dst.is_file() or dst==out/'LOCAL_READBACK.json',(f,ref)
    size=sum(f.stat().st_size for f in set(files)|set(raw.rglob('*')) if f.is_file())
    previous=sum(f.stat().st_size for n in ['t971_rank','t971_report','t972_finite','t972_report'] for f in (R/n).rglob('*') if f.is_file())
    assert size+2**20<448*2**20 and size+previous+2**20<2**30
    t.receipt(files,out/'LOCAL_READBACK.json');t.check_receipt(out/'LOCAL_READBACK.json')
    print(len(files),size,size+previous,fixed.sha(out/'LOCAL_READBACK.json'))
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);cal.resource();seal()
