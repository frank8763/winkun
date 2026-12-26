"""Hash the documents and supplemental evidence after the physical service exits."""
from pathlib import Path
import fcntl
import hashlib
import re
import shutil
import zipfile
from t1073_analysis import D, R, OLD, DEV, NEW, PAPER, ROOT, read, _sha, guard, _retired
from t1071_reader import t
from t1073_analysis import original_receipt, ALT

E=Path(__file__).resolve().parent
def main():
    guard()
    state=read(PAPER/'NUMERICAL_CHECK.json')
    paths=[PAPER/'NUMERICAL_CHECK.json', PAPER/'S6_READBACK.txt', PAPER/'ENDPOINTS.json']
    assert read(PAPER/'ENDPOINTS.json')['source_sha256']==_sha(PAPER/'NUMERICAL_CHECK.json')
    paths.extend(sorted(f for f in (PAPER/'mpl').glob('*') if f.is_file()))
    for h, tag in [(OLD,'T1071_FACTOR'),(DEV,'T1072_PAIR'),(NEW,'T1073_FACTOR')]:
        auth=D/(tag+'_AUTHORIZATION.json')
        info=read(auth)
        assert _retired(info['service_pid'],info['service_ticks'])
        f=original_receipt(h)
        assert _sha(f)==state['receipts'][h.name]['sha256']
        t.check_receipt(f)
        paths.append(f)
    paths += [ALT/'LOCAL_READBACK.json',D/'T1073_READONLY_PROTOCOL.md',E/'t1073_offline.sh']
    paths += sorted(E.glob('t1073_*.py')) + sorted(E.glob('t1072_*.py'))
    paths += [E/'t1072_chain.sh',E/'t1073_chain.sh',E/'paper_t1068/assemble.py',E/'paper_t1068/factor.py']
    paths += [D/n for n in ('T1072_PAIR_PROTOCOL.md','T1072_PAIR_RESULTS.md','T1073_FACTOR_RESULTS.md',
          'T1073_MANUSCRIPT_ADDENDUM.md','T1073_PAIRS.md','T1073_RESPONSE.png','T1073_Supplement_S6.zip')]
    assert len(paths)==len(set(paths))
    for p in paths:
        assert p.is_file() and p.stat().st_size
        if p.suffix=='.md':
            for link in re.findall(r'\]\(([^)]+)\)',p.read_text()):
                if link.startswith('https://'):continue
                target=(p.parent/link.split('#')[0]).resolve()
                assert target.is_relative_to(ROOT) and target.exists(),(p,link)
    with zipfile.ZipFile(D/'T1073_Supplement_S6.zip') as z:
        assert z.testzip() is None
        manifest=z.read('SHA256SUMS.txt').decode().splitlines()
        assert len(manifest)==len(z.namelist())-1
        for line in manifest:
            sha,name=line.split('  ')
            assert hashlib.sha256(z.read(name)).hexdigest()==sha
    assert 'PASS: 128 prefixes' in (PAPER/'S6_READBACK.txt').read_text()
    report_bytes=sum(f.stat().st_size for f in paths)
    assert report_bytes + 8*2**20 < 32*2**20
    assert sum(state['receipts'][h.name]['bytes'] for h in (DEV,NEW))+32*2**20<2**30
    assert shutil.disk_usage(PAPER).free>40*2**30
    dest=PAPER/'LOCAL_READBACK.json'
    assert not dest.exists()
    t.receipt(paths,dest)
    t.check_receipt(dest)
    print('PASS',len(paths),report_bytes,_sha(dest))

if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()

