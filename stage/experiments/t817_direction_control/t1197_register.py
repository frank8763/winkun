"""One registration, one dispatch per step. No scores are decoded in preflight."""
from t1178_control import *
from t1192s_register import partition
P=D/'T1197_ENDPOINT_ORDER_PROTOCOL.md'
PRE='7572c0e758a66f800ed802ca2f0f304f97b851076b8d37ab5021290b78792cd7'
def freeze():
    parent=R/'t1196_remainder_event'
    assert sha(P)=='37f38862040a151f9f919b6d114fab62827c9ac6e950f9b4515510145d2f6c97'
    rh='259a8fd3ed6daaf9ca97e59d89108be9e9a19dfc539c44d87e580da43bd3f51b'
    pins={rel(parent/'RECEIPT.sha256'):rh}
    for f in ['RECEIPT.sha256','SHA256.txt']:
        verify(pins)
        for x in (parent/f).read_text().splitlines():
            assert pins.setdefault(x[66:],x[:64])==x[:64]
    assert len(pins)==4357 and all(rel(f) in pins for f in parent.iterdir())
    assert load(parent/'LOCAL_READBACK.json')['status_after']==PRE==sha(S)
    assert sha(parent/'RESULT.json')=='3b740194222925b1bc97c54895cb49e6f54a747e882d36b7384b3f843ce91f55'
    c=load(parent/'CLOSEOUT.json')
    assert len(c['attempts'])==6 and not list(parent.glob('FAILURE*')) and all(k==1 for k in c['attempts'].values())
    r=load(parent/'REGISTRATION.json')
    assert sha(parent/'REGISTRATION.json')=='46aa69ec641d252c8be1ed88a151b777c741d8206df2816047aa6539ec9e1e33'
    old=R/'t1195_heading_collision'
    assert len(list(old.iterdir()))==12 and all(rel(p) in pins for p in old.iterdir())
    assert not (old/'INDEPENDENT_START.json').exists()
    ids=set(map(tuple,r['retired']))
    for f in parent.glob('*.json'):
        if f.stem in [v[0] for v in r['roles']]:continue
        d=load(f)
        if d.get('pid') and d.get('ticks'):ids.add((d['pid'],d['ticks']))
    for f in [Path(__file__).resolve(),E/'t1197_sources.py',E/'t1196_sources.py',E/'t1195_sources.py',
              E/'t1182_cold.py',E/'t1182_main.py',E/'t1165_compare.py',E/'t1192s_register.py',E/'t1178_control.py',
              E/'t1189_io.py',D/'T1180_COLUMN_HANDOFF.md',D/'T1196_REMAINDER_EVENT_PROTOCOL.md',
              C/'REGISTRATION.json',R/'t1128_factory/ASSEMBLY_CONTRACT.json']:
        assert pins.setdefault(rel(f),sha(f))==sha(f)
    logs=list((C/'physical').glob('slot*/*/ticks.jsonl.gz'))
    assert len(logs)==572 and all(rel(p) in pins for p in logs)
    for d in ['t1184_wheel_constraint','t1185_wheel_score','t1192s_missing_terms','t1195s_column_recovery']:
        assert all(rel(p) in pins for p in (R/d).iterdir())
    rec=load(R/'t1184_wheel_constraint/COLD5.json')['findings']
    split=partition(rec)
    assert all(split[k]==r['source'][k] for k in split)
    ds=list((C/'physical').glob('slot*/*/decisions.jsonl'))
    assert sorted(p.parent.name for p in ds)==sorted(rec) and all(rel(p) in pins for p in ds)
    return pins,ids,dict(parent=rel(parent),parent_receipt=rh,**split)
if __name__=='__main__':
    roles=[['COLD5','t1197_cold.py'],['MAIN5','t1197_gpu.py'],['CHECK','t1197_check.py'],
           ['INDEPENDENT','t1197_independent.py'],['MAIN','t1197_main.py'],['RESULT','t1197_reconcile.py']]
    launch('T1197','t1197_endpoint_order',P,PRE,freeze,roles,
        dict(MiB=96,physics=0,policy_queries=0,train_only=True,decision=5,frames=3432,masks=256,
          arms=572,blocks=143,steer=286,pairs=858,tie=1e-10,compare=1e-9,per_arm=400,ticks_per_route=482808,endpoint_projections=292864,factors=8,rank_pairs=1895))
