"""One immutable registration and a single dispatch of each diagnostic stage."""
from t1178_control import *
P=D/'T1186_WHEEL_TAIL_PROTOCOL.md'
S0='38d959f44c10c2a66b7e9a4ff5033cdab45c4ce67d8125f8664527f36992ddf2'
def freeze():
    assert sha(P)=='2c3a60d228529c9f662bb8cfba3dc75f24bab4c069bfc3528bcc9a70efc0c496'
    path=R/'t1185_wheel_score'
    rh='f7db3e0d712bad7a6a0639e62d9784a396221db73783e9f21c740934ab36a151'
    assert sha(path/'RECEIPT.sha256')==rh
    pins={rel(path/'RECEIPT.sha256'):rh}
    for f in ['RECEIPT.sha256','SHA256.txt']:
        verify(pins)
        for line in (path/f).read_text().splitlines():
            assert pins.setdefault(line[66:],line[:64])==line[:64]
    assert len(pins)==3927 and load(path/'LOCAL_READBACK.json')['status_after']==S0
    assert sha(path/'RESULT.json')=='379cb8a71ebb05cdb643d1dd0eb0fc53015f660eefe4f4578603fc1e592238b6'
    assert not load(path/'RESULT.json')['training_authorized']
    assert load(path/'CLOSEOUT.json')['attempts']==dict(INDEPENDENT=1,MAIN=1,RESULT=1)
    assert pins[rel(R/'t1184_wheel_constraint/RECEIPT.sha256')]=='8eb32a72c1922f63656d1a843ddc56a376f32b40aa4c56642386f98279b8ae54'
    for f in [Path(__file__).resolve(),E/'t1165_compare.py',D/'T1183_ORDER_HANDOFF.md',D/'T1113_ACTOR_DECISION.md',D/'T1091_R1_NEXT_MINIMAL_DATA_CONTRACT.md']:
        assert pins.setdefault(rel(f),sha(f))==sha(f)
    ids=set(map(tuple,load(path/'REGISTRATION.json')['retired']))
    for f in path.glob('*.json'):
        d=load(f)
        if d.get('ticks'):ids.add((d['pid'],d['ticks']))
    for folder in ['t1181_visible_state','t1184_wheel_constraint']:
        for tag in ('COLD','MAIN'):
            for suffix in ('5.json','5.npy','6.json','6.npy'):
                assert rel(R/folder/(tag+suffix)) in pins
    for folder in ['t1182_visible_score','t1185_wheel_score']:
        for tag in ['INDEPENDENT.json','MAIN.json','RESULT.json']:assert rel(R/folder/tag) in pins
    logs=list((C/'physical').glob('slot*/*/ticks.jsonl.gz'))
    assert len(logs)==len(set(f.parent.name for f in logs))==572
    assert all(rel(f) in pins for f in logs)
    return pins,ids,dict(parent=rel(path),read_only_inputs=True,preflight='SHA_KEYS_PARTITION_COUNT_RESOURCES',prior_receipt=rh)
if __name__=='__main__':
    launch('T1186','t1186_wheel_tail',P,S0,freeze,[['INDEPENDENT','t1186_cold.py'],['MAIN','t1186_main.py'],['RESULT','t1186_compare.py']],
        dict(MiB=40,train_only=True,physics=0,policy_queries=0,forecast=0,versions=2,windows=[5,6],
             ticks_per_route=482808,arms=572,histories=72,steer=286,blocks=143,tail=58,rank_ties='full_key'))
