import fcntl,re
from t980_verify import *
def seal(n,root,report,extra=()):
    assert not (report/'LOCAL_READBACK.json').exists()
    t.check_receipt(root/'LOCAL_READBACK.json')
    files={*E.glob(f't{n}_*'),*D.glob(f'T{n}_*'),*extra,root/'LOCAL_READBACK.json',*report.glob('*.json')}
    for f in list(files):
        if f.suffix=='.md':
            for link in re.findall(r'\]\(([^)\n]+)\)',f.read_text()):
                if link.startswith(('http','#')):continue
                files.add((f.parent/link.split('#')[0]).resolve())
    for f in files:assert f.is_file() and f.resolve().is_relative_to(fixed.ROOT) and f.stat().st_size,f
    t.receipt(sorted(files),report/'LOCAL_READBACK.json')
    t.check_receipt(report/'LOCAL_READBACK.json')
    print(n,len(files),fixed.sha(report/'LOCAL_READBACK.json'))
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);s.cal.resource()
        d=read(REPORT/'DETAIL.json')
        assert d['source']==fixed.sha(OUT/'LOCAL_READBACK.json') and s.end('audit')['analysis']['passed']
        assert d['procs']==process(OUT,EXPECTED,974101,37817822)
        assert sum(f.stat().st_size for d in [REPORT,OUT] for f in d.rglob('*') if f.is_file())<799*2**20
        seal(980,OUT,REPORT,[E/'t969_analysis.py'])
