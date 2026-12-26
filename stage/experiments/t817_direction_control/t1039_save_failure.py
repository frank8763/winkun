import json,hashlib,os
from pathlib import Path
from t1026_early import t,guard,write
from t990_confirm import _sha,_receipt,_retired,_ledger
D,E,R=[Path(os.getenv(k)).resolve() for k in ['D','E','R']]
guard()
f=E/'t1039_accounting.py';old=D.parent/'global_static_fixed_accounting_failure_AUTHORIZATION.json';new=D/'T1039_ACCOUNTING_AUTHORIZATION.json'
s=f.read_text()
src=s[:s.index('    strata=')]+"""    strata=[np.flatnonzero(np.arange(64)//8==k) for k in range(8)]
    ix=np.hstack([rng.choice(g,size=(10000,len(g)),replace=True) for g in strata])
    ok=valid.reshape(8,8)
    errs={k:((v-truth)*1000).reshape(8,8) for k,v in models.items()}
    den=ok[ix].sum(axis=(1,2)); keep=den>0
    rms={k:np.sqrt((errs[k][ix]**2*ok[ix]).sum(axis=(1,2))[keep]/den[keep]) for k in models}
"""+s[s.index('    diff=rms'):]
for path,code in [(old,src),(new,s)]:
    for k,v in json.loads(path.read_bytes())['inputs'].items():
        assert (hashlib.sha256(code.encode()).hexdigest() if Path(k).name==f.name else _sha(Path(k)))==v
q=R/'t1038_failure_receipt/LOCAL_READBACK.json';assert _sha(q)=='c102cdc488b3f405b270e8e533cb82792442a81757c2e4115175a16a2dfdb8f1'
t.check_receipt(q)
r=R/'t1037_factor';auth=D/'T1037_FACTOR_AUTHORIZATION.json'
receipt=_receipt(r,auth,guard)
read=lambda f:json.loads(f.read_bytes())
spec=read(auth);assert _retired(spec['service_pid'],spec['service_ticks'])
starts=list(r.rglob('START.json'));assert len(starts)==58
for u in starts:
    x=read(u);assert _retired(x['pid'],x['ticks']) and read(u.parent/'END.json')['state']=='PASS' and x['auth']==_sha(auth)
for j,(k,v) in enumerate(spec['inputs'].items()):
    if j%64==0:guard()
    assert _sha(Path(k))==v,k
ledgers={k:_ledger(r/k,read(r/k/'SAMPLING.json')) for k in ['center','measure','sequence']}
print('verified',len(spec['inputs']),receipt,len(starts),[len(v['pauses']) for v in ledgers.values()])
assert not any(any((R/k).iterdir()) for k in ('t1039_accounting_failure','t1039_accounting'))
if __import__('sys').argv[-1]=='close':
    out=R/'t1039_failure_receipt';out.mkdir(exist_ok=True)
    with (out/'initial.py.txt').open('x') as a:a.write(src)
    write(out/'FAILURE.json',dict(state='FAILED',preblind=False,source='terminal report, recorded after exit',errors=['index 14 out of bounds for axis 0 with size 8','index 16 out of bounds for axis 0 with size 8'],result=False,physical=receipt,physical_starts=58,physical_inputs=len(spec['inputs']),ledger=ledgers))
    fs=[f,old,new,q,D/'T1039_FAILURE.md',D/'T1039_ACCOUNTING_PROTOCOL.md',r/'LOCAL_READBACK.json',Path(__file__).resolve(),*out.iterdir()]
    t.receipt(fs,out/'LOCAL_READBACK.json');print(_sha(out/'LOCAL_READBACK.json'))
