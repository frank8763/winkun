"""Immutable supplement to the failed T1192 registration, never dispatch legacy tasks."""
from t1178_control import *
P=D/'T1192S_MISSING_TERMS_PROTOCOL.md'
S0='cc17f5c64c765e20926d604c39d7858844f1145e5a3af467c6e7d21ec2af6aca'
def partition(records):
    fam={n:n.split('-V')[0] for n in records}
    def digest(s):return hashlib.sha256(s.encode()).hexdigest()
    assert all(int(digest('T1091-R1-layout-split-v1|'+s),16)%100<60 for s in fam.values())
    comps={s:{s} for s in set(fam.values())}
    seen={}
    for n,f in fam.items():
        g=seen.setdefault(records[n]['input'][0],f)
        new=comps[f]|comps[g]
        for key in new:comps[key]=new
    heads=sorted({min(v) for v in comps.values()},key=lambda v:digest('T1192-fold-v1|'+v))
    fold={n:heads.index(min(comps[f]))%5 for n,f in fam.items()}
    assert len(fold)==572 and len(seen)==72 and set(fold.values())==set(range(5))
    assert len({(records[n]['input'][0],j) for n,j in fold.items()})==72
    assert len({(fam[n],j) for n,j in fold.items()})==len(comps)
    return dict(fold=fold,heads=heads,families=len(comps),histories=len(seen))
def freeze():
    assert sha(P)=='32f16df072fb9497bebc78dee01983b122fea65bb269df7c46a73995d78f3b0c'
    assert sha(D/'T1192_LONGITUDINAL_FORECAST_PROTOCOL.md')=='47bda442476296fa7618636984b9fbab520ae1d7de9d348a469c866b8c38ffcd'
    prev=R/'t1191_cross_beat_progress';old=R/'t1192_longitudinal_forecast'
    pins={};ids=set()
    suffix=S.read_bytes()
    for path,rh in [(old,'f7b4ea58d766ba5280833c2b0538d9c9bfc2318f187e34557b73183a0c2e2ace'),
                    (prev,'c941b40916db874360b01d9a06ee5248f526b6e582aaa350c366214da738f05c')]:
        pins[rel(path/'RECEIPT.sha256')]=rh
        for f in ['RECEIPT.sha256','SHA256.txt']:
            verify(pins)
            for line in (path/f).read_text().splitlines():
                assert pins.setdefault(line[66:],line[:64])==line[:64]
        assert all(rel(p) in pins for p in path.iterdir())
        rec=load(path/'LOCAL_READBACK.json')
        assert rec['status_after']==hashlib.sha256(suffix).hexdigest()
        entry=(path/'STATUS_ENTRY.md').read_bytes()
        assert suffix.startswith(entry)
        suffix=suffix[len(entry):]
        assert rec['status_before']==hashlib.sha256(suffix).hexdigest()
        reg=load(path/'REGISTRATION.json')
        ids.update(map(tuple,reg['retired']))
        for name,h in reg['pins'].items():assert pins.setdefault(name,h)==h
        for f in path.glob('*.json'):
            if f.stem.endswith(('_START','_IDENTITY')) or f.name in ['REGISTRATION.json','LOCAL_READBACK.json','CLOSEOUT.json','CLOSEOUT_CORRECTED.json'] or f.name.startswith('FAILURE'):
                d=load(f)
                if d.get('ticks'):ids.add((d['pid'],d['ticks']))
    assert sha(old/'REGISTRATION.json')=='95379c0984dbb9cf7af268a670d9a8cb12a46c4ffbbef820ba9efe4c4888169e'
    assert sha(prev/'RESULT.json')=='6b5e9b2780daeb60a2bed599310607e69f5f13f8ef9e56f7380f7750802ec700'
    assert bytes_used(old)<32*2**20 and not (old/'RESULT.json').exists()
    for p in [*E.glob('t1192*.py'),D/'T1192_LONGITUDINAL_FORECAST_PROTOCOL.md',E/'t1165_compare.py',D/'T1113_ACTOR_DECISION.md',D/'T1091_R1_NEXT_MINIMAL_DATA_CONTRACT.md']:
        assert pins.setdefault(rel(p),sha(p))==sha(p)
    for folder in ['t1178_ego','t1181_visible_state','t1184_wheel_constraint']:
        for rt in ['COLD5','MAIN5']:
            for suff in ['.npy','.json']:assert rel(R/folder/(rt+suff)) in pins
    rec=load(R/'t1184_wheel_constraint/COLD5.json')['findings']
    assert sorted(rec)==sorted(load(R/'t1184_wheel_constraint/MAIN5.json')['findings'])
    for name in ['ticks.jsonl.gz','decisions.jsonl']:
        files=list((C/'physical').glob('slot*/*/'+name))
        assert sorted(p.parent.name for p in files)==sorted(rec) and all(rel(p) in pins for p in files)
    for u in ['COLD_VALUE','CUDA_VALUE','INDEPENDENT','MAIN']:assert rel(R/'t1185_wheel_score'/(u+'.json')) in pins
    return pins,ids,dict(parent=rel(old),read_only_inputs=True,**partition(rec))
if __name__=='__main__':
    routes=[['COLD5','t1192s_complex.py'],['MAIN5','t1192s_tensor.py'],['CHECK','t1192s_check.py'],
            ['INDEPENDENT','t1192s_scalar.py'],['MAIN','t1192s_batch.py'],['RESULT','t1192s_summary.py']]
    launch('T1192S','t1192s_missing_terms',P,S0,freeze,routes,
           dict(MiB=96,physics=0,policy_queries=0,arms=572,histories=72,folds=5,pairs=858,
                step=500,per_arm=400,decoded=197380,log_rows=482808,compare=1e-9,tie=1e-10,
                train_only=True,original_registration_failed=True))
