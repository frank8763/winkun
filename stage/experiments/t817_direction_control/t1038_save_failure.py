from pathlib import Path
import os,json,hashlib
D,E,R=[Path(os.getenv(k)) for k in ['D','E','R']]
src=(E/'t1038_audit.py').read_text();sha=lambda s:hashlib.sha256(s.encode()).hexdigest()
def code(before,after):
    global src
    assert before in src
    src=src.replace(before,after);versions[sha(src)]=src
versions={sha(src):src}
code("if role in ('zero','verify','forecast','check')", "if role in ('zero','verify','test_read','read','forecast','check')")
code("work = OUT/role; rows = [v for arr in workers.supervise(work, d, role, HERE) for v in arr]","work = OUT/(role+'_workers'); work.mkdir(); rows = [v for arr in workers.supervise(work, d, role, HERE) for v in arr]")
code(src[src.index("        work=OUT/role\n"):src.index("    elif role == 'forecast':")],"        result = s.l.record(OUT/role, lambda: run_read(role,d))\n")
code("work = OUT/(role+'_workers'); work.mkdir(); rows = [v for arr in workers.supervise(work, d, role, HERE) for v in arr]","rows = [v for arr in workers.supervise(OUT/role, d, role, HERE) for v in arr]")
code("result = s.l.record(OUT/role, lambda: run_read(role,d))","result = run_read(role,d)")
code("s.l.record(OUT/role, lambda: result)","s.record(OUT/role, lambda: result)")
auths=sorted(D.glob('T1038*AUTHORIZATION.json'))
assert len(auths)==8 and {json.loads(f.read_bytes())['inputs'][str(E/'t1038_audit.py')] for f in auths}==set(versions)
print('reconstructed',len(versions),'locked source digests for',len(auths),'records')

from t1026_early import t,guard,write
from t990_confirm import _retired,_sha,_receipt
guard()
paths=sorted(R.glob('t1038_*'))
assert len(paths)==8
starts=[json.loads(f.read_bytes()) for p in paths for f in p.rglob('START.json')]
assert all(_retired(s['pid'],s['ticks']) for s in starts)
assert len(starts)==84 and all(s['auth'] in {_sha(f) for f in auths} for s in starts)
for f in auths:
    for k,v in json.loads(f.read_bytes())['inputs'].items():
        if k!=str(E/'t1038_audit.py'):assert _sha(Path(k))==v
assert _sha(R/'t1038_evidence/FORECAST.json')=='8a8d2be538a4787b8068d0163bbf7c8f7437e7e3988f848516f250c533deb10d'
assert len({ _sha(f) for f in R.glob('t1038*/test_read/RESULT.json')})==1
assert len(list(R.glob('t1038*/FORECAST.json')))==1
receipt=_receipt((R/'t1037_factor').resolve(),(D/'T1037_FACTOR_AUTHORIZATION.json').resolve(),guard)
print(receipt)
if __name__=='__main__' and __import__('sys').argv[-1]=='close':
    out=R/'t1038_failure_receipt';out.mkdir()
    for digest,code_text in versions.items():
        f=out/(digest+'.py.txt')
        with f.open('x') as stream:stream.write(code_text)
        assert _sha(f)==digest
    write(out/'SUMMARY.json',dict(registrations=len(auths),starts=len(starts),retired=True,failures={p.name:[str(v) for v in sorted(p.rglob('FAIL*'))] for p in paths},blind=False,trial='failed',forecasts=1,physical=receipt,source_reconstruction=True))
    files=auths+[f for p in paths for f in p.rglob('*') if f.is_file()]+sorted(E.glob('t1038_*.*'))+[D/'T1038_FAILURE.md',D/'T1039_ACCOUNTING_PROTOCOL.md']+list(out.iterdir())
    t.receipt([f.resolve() for f in files],out/'LOCAL_READBACK.json')
    print(len(files),_sha(out/'LOCAL_READBACK.json'))
