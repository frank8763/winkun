"""Install only the exact staged status file. Do not invoke the previous seal entry."""
import fcntl,os,sys,time,hashlib,subprocess,re
from t1141_io import x,O,E,D,R,STATUS,PRIOR,services,retired,rel,get,BASE
TMP=O/'STATUS.tmp';PLAN=O/'STATUS_RECOVERY_PLAN.json';ACK=O/'STATUS_RECOVERY.json';BOOK=O/'STATUS_RECOVERY.sha256'
NOTE=D/'T1141_STATUS_RECOVERY.md';SCRIPT=E/'t1141_status_recovery.py'
FAIL=O/'T1141_FAIL_1797611929594344415.json';REC=O/'RECEIPT.sha256'
NEW='6ba6a732332aa2ea23ebb652da5bb79241588fff5f77620fa311bdcab40bae98'
def validate(g):
    g.check(True);services()
    assert not (O/'STOP').exists() and not ACK.exists() and not BOOK.exists()
    assert x.sha(REC)=='e050979dd009481082e1c3de0d58443a8742354a206558fc1e2a9d49a9875936'
    assert x.sha(FAIL)=='b13f7a6ac726eb8f9b539c69c93ab13ecc2bf50a99327e86780b24230c2a8144'
    assert x.sha(O/'CLOSE_PLAN.json')=='b720862977e93e454ef1c029c6522a1ccd88a6e21ae6e359fe9f95a0720ba5a8'
    seen={}
    for p in [REC,O/'SHA256.txt']:
        subprocess.run(['sha256sum','--quiet','-c',str(p)],cwd=x.ROOT,check=True,timeout=60)
        for r in p.read_text().splitlines():
            g.check();k=r[66:];dest=x.ROOT/k
            assert dest.resolve().is_relative_to(x.ROOT) and k not in seen and x.sha(dest)==r[:64],k
            seen[k]=r[:64]
    v=get('LOCAL_READBACK');error=x.read(FAIL);assert v['files']+2==len(seen)==592
    assert v['status']=='LOCAL_READBACK_PASS' and v['decision']=='NO-GO' and not v['actor_updates']
    assert retired(error)==retired(v)==[212050,11782898]
    for pid,tick in v['retired']:retired(dict(pid=pid,ticks=tick))
    assert x.sha(STATUS)==PRIOR==v['status_before'] and x.sha(TMP)==NEW==v['status_after']
    entry=(O/'STATUS_ENTRY.md').read_bytes();assert TMP.read_bytes()==entry+STATUS.read_bytes()
    for base,txt in [(STATUS.parent,entry.decode())]+[(D,p.read_text()) for p in D.glob('T1141*.md')]:
        for k in re.findall(r'\]\(([^)]+)\)',txt):
            if k.startswith('https://'):continue
            name=(base/k).resolve();assert name.is_relative_to(x.ROOT) and name.exists(),k
    pins={rel(p):x.sha(p) for p in [REC,FAIL,NOTE,SCRIPT]}
    files=[p for p in [*O.rglob('*'),*D.glob('T1141*'),*E.glob('t1141*')] if p.is_file()]
    assert {rel(p) for p in files}-(set(seen)|set(pins))=={rel(TMP)}|({rel(PLAN)} if PLAN.exists() else set())
    assert sum(p.stat().st_size for p in files)+65536<v['budget']==16*2**20
    g.check(True);assert time.monotonic()-g.start<120
    return pins
def main():
    with x.locked(),(R.parent/'.stage_native_exclusive.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);g=x.Guard()
        pins=validate(g)
        if sys.argv[1]=='plan':
            x.write(PLAN,dict(pins=pins,seconds=120,before=PRIOR,after=NEW,scope='status installation only',**BASE,**x.identity()))
            print('status plan',x.sha(PLAN));return
        assert sys.argv[1]=='install'
        p=x.read(PLAN);assert p['pins']==pins and p['before']==PRIOR and p['after']==NEW
        uid=retired(p);pins[rel(PLAN)]=x.sha(PLAN);g.check(True);services()
        assert not (O/'STOP').exists() and time.monotonic()-g.start<120 and x.sha(STATUS)==PRIOR and x.sha(TMP)==NEW
        os.replace(TMP,STATUS);assert x.sha(STATUS)==NEW
        x.write(ACK,dict(status='STATUS_INSTALLED_AND_VERIFIED',status_before=PRIOR,status_after=NEW,
            seal_pid_ticks=retired(x.read(FAIL)),plan_pid_ticks=uid,original_members=592,original_receipt=x.sha(REC),
            resources=g.stats(),**x.identity(),**BASE))
        pins[rel(ACK)]=x.sha(ACK)
        with BOOK.open('x') as out:
            for k,h in sorted(pins.items()):out.write(h+'  '+k+'\n')
        subprocess.run(['sha256sum','--quiet','-c',str(BOOK)],cwd=x.ROOT,check=True,timeout=30)
        print('installed',x.sha(STATUS),x.sha(BOOK))
if __name__=='__main__':main()
