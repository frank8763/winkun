"""One immutable registration and a single dispatch of each diagnostic stage."""
from t1178_control import *
P=D/'T1187_SEGMENT_GEOMETRY_PROTOCOL.md'
S0='9c7e31161c8d91a99ac025305ba30ee45a547762f5fb8b026c977c9695b76a07'
def freeze():
    assert sha(P)=='b330dafb573385aefaddcb635c3cae8771c084f0c2d8f9b1096e7c6d37c1c06b'
    path=R/'t1186_wheel_tail'
    rh='da57d066cec400a7f3c5d94ee5649a01fd89d2b43c14137881b7494374b7c928'
    assert sha(path/'RECEIPT.sha256')==rh
    pins={rel(path/'RECEIPT.sha256'):rh}
    for f in ['RECEIPT.sha256','SHA256.txt']:
        verify(pins)
        for line in (path/f).read_text().splitlines():
            assert pins.setdefault(line[66:],line[:64])==line[:64]
    assert len(pins)==3949 and load(path/'LOCAL_READBACK.json')['status_after']==S0
    assert sha(path/'RESULT.json')=='cb735c33d69c0fafaf09a1b834121366eae0e18f2cfa62508f3822ec532d123e'
    assert not load(path/'RESULT.json')['training_authorized']
    assert load(path/'CLOSEOUT.json')['attempts']==dict(INDEPENDENT=1,MAIN=1,RESULT=1)
    assert pins[rel(R/'t1184_wheel_constraint/RECEIPT.sha256')]=='8eb32a72c1922f63656d1a843ddc56a376f32b40aa4c56642386f98279b8ae54'
    for f in [Path(__file__).resolve(),E/'t1165_compare.py',D/'T1183_ORDER_HANDOFF.md',D/'T1113_ACTOR_DECISION.md',D/'T1091_R1_NEXT_MINIMAL_DATA_CONTRACT.md']:
        assert pins.setdefault(rel(f),sha(f))==sha(f)
    ids=set(map(tuple,load(path/'REGISTRATION.json')['retired']))
    for f in path.glob('*.json'):
        d=load(f)
        if d.get('ticks'):ids.add((d['pid'],d['ticks']))
    for f in [E/'t1182_main.py',E/'t1182_cold.py',E/'t1177_gpu.py',C/'REGISTRATION.json',R/'t1128_factory/ASSEMBLY_CONTRACT.json']:
        assert pins[rel(f)]==sha(f)
    for folder in ['t1184_wheel_constraint']:
        for tag in ('COLD','MAIN'):
            for suffix in ('5.json','5.npy','6.json','6.npy'):
                assert rel(R/folder/(tag+suffix)) in pins
    for folder in ['t1186_wheel_tail','t1185_wheel_score']:
        for tag in ['INDEPENDENT.json','MAIN.json','RESULT.json']:assert rel(R/folder/tag) in pins
    logs=list((C/'physical').glob('slot*/*/ticks.jsonl.gz'))
    assert len(logs)==len(set(f.parent.name for f in logs))==572
    assert all(rel(f) in pins for f in logs)
    return pins,ids,dict(parent=rel(path),read_only_inputs=True,preflight='SHA_KEYS_PARTITION_COUNT_RESOURCES',prior_receipt=rh)
if __name__=='__main__':
    launch('T1187','t1187_segment_geometry',P,S0,freeze,[['INDEPENDENT','t1187_cold.py'],['MAIN','t1187_main.py'],['RESULT','t1187_compare.py']],
        dict(MiB=96,train_only=True,physics=0,policy_queries=0,forecast=0,versions=1,windows=[5,6],
             ticks_per_route=482808,arms=572,histories=72,steer=286,blocks=143,person_times=837648,max_hybrids=73216,rank_ties='first_step_part'))
