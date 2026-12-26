"""One registration, one dispatch per step. No scores are decoded in preflight."""
from t1178_control import *
from t1192s_register import partition
P=D/'T1193_STEERING_INTERACTION_PROTOCOL.md'
PRE='da64d3059681b4a9e15320593f11b2ad5e3c0130b1fd8c2f3bce97ec79fb3b65'
def freeze():
    parent=R/'t1192s_missing_terms'
    assert sha(P)=='e9b19b0e75e26c3eed978292046d7092cd7be1c238b83e5679b6e758dc231784'
    rh='ad6d4b3ea79fffdf3638be2e6437bced739e2ee8bff7f03e2425bf300e9dd834'
    pins={rel(parent/'RECEIPT.sha256'):rh}
    for f in ['RECEIPT.sha256','SHA256.txt']:
        verify(pins)
        for x in (parent/f).read_text().splitlines():
            assert pins.setdefault(x[66:],x[:64])==x[:64]
    assert len(pins)==4201 and all(rel(f) in pins for f in parent.iterdir())
    assert load(parent/'LOCAL_READBACK.json')['status_after']==PRE==sha(S)
    assert sha(parent/'RESULT.json')=='a5273f787d34e86b2ca777a1847dc475284baed8e9308f37f4b3a3f189fe91f0'
    c=load(parent/'CLOSEOUT.json')
    assert c['dispatches']['MAIN']==2 and c['failures_before_identity']==1 and all(k==1 for k in c['attempts'].values())
    r=load(parent/'REGISTRATION.json')
    ids=set(map(tuple,r['retired']))
    for f in parent.glob('*.json'):
        if f.stem in [v[0] for v in r['roles']]:continue
        d=load(f)
        if d.get('pid') and d.get('ticks'):ids.add((d['pid'],d['ticks']))
    for f in [Path(__file__).resolve(),E/'t1193_sources.py',E/'t1165_compare.py',E/'t1192s_register.py',
              E/'t1091_r1_exporter.py',E/'t1091_r1_cold.py',D/'T1113_ACTOR_DECISION.md',D/'T1091_R1_NEXT_MINIMAL_DATA_CONTRACT.md',
              R/'t1128_factory/ASSEMBLY_CONTRACT.json',R/'t1097_returns/FIELD_UNIT_MAP.json']:
        assert pins.setdefault(rel(f),sha(f))==sha(f)
    for sub in ['t1185_wheel_score','t1189_half_wheel_pose','t1192s_missing_terms']:
        for stem in ['INDEPENDENT','MAIN','RESULT']:assert rel(R/sub/(stem+'.json')) in pins
    rec=load(R/'t1184_wheel_constraint/COLD5.json')['findings']
    split=partition(rec)
    assert all(split[k]==r['source'][k] for k in split)
    ds=list((C/'physical').glob('slot*/*/decisions.jsonl'))
    assert sorted(p.parent.name for p in ds)==sorted(rec) and all(rel(p) in pins for p in ds)
    return pins,ids,dict(parent=rel(parent),parent_receipt=rh,**split)
if __name__=='__main__':
    roles=[['COLD5','t1193_cold.py'],['MAIN5','t1193_gpu.py'],['CHECK','t1193_check.py'],
           ['INDEPENDENT','t1193_independent.py'],['MAIN','t1193_main.py'],['RESULT','t1193_reconcile.py']]
    launch('T1193','t1193_steering_interaction',P,PRE,freeze,roles,
        dict(MiB=64,physics=0,policy_queries=0,train_only=True,frames_per_route=3432,synthetic_max=8,
          arms=572,blocks=143,steer=286,pairs=858,tie=1e-10,compare=1e-9,midpoints_per_arm=100,ticks_decoded=0))
