"""Append a new manuscript audit manifest without rewriting a registered artifact."""
from pathlib import Path
import fcntl,re
import t985_ledger
from t985_readback import OUT,REPORT,E,D,R,read,write,prior,t,s,fixed
from t985_summary import TARGET,IMAGE,CROSS

if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not s.cal.resource()['overlap'] and not (REPORT/'LOCAL_READBACK.json').exists()
        a,score,procs=prior()
        assert read(REPORT/'DETAIL.json')['procs']==procs and len(procs)==40
        assert IMAGE.stat().st_size>10000
        ledger=t985_ledger.summary()
        rec=REPORT/'ISOLATION.json'
        if not rec.exists():write(rec,ledger)
        assert read(rec)==ledger
        files={TARGET,IMAGE,rec,CROSS,REPORT/'DETAIL.json',OUT/'LOCAL_READBACK.json',
               OUT/'score/RESULT.json',OUT/'audit/RESULT.json',OUT/'schedule/RESULT.json',
               s.AUTH,s.SOURCES,s.PROTO,D/'NEXT_AFTER_T983.md',
               *[E/f't985_{stem}.py' for stem in ('pairs','independent','workers','trial','plot','readback','ledger','summary','seal')]}
        for role in ('center','measure'):
            files.update([OUT/role/'SAMPLING.json',OUT/role/'ISOLATION.jsonl'])
        for target in re.findall(r'\]\(([^)]+)\)',TARGET.read_text()):
            ref=(TARGET.parent/target).resolve()
            if ref!=REPORT/'LOCAL_READBACK.json':assert ref in files and ref.is_file(),ref
        assert sum(f.stat().st_size for root in (OUT,REPORT) for f in root.rglob('*') if f.is_file())<960*2**20
        t.receipt(sorted(files),REPORT/'LOCAL_READBACK.json')
        print(len(files),fixed.sha(REPORT/'LOCAL_READBACK.json'),a['analysis']['support']['eligible'])
