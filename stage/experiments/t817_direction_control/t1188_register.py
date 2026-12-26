"""One immutable registration and a single dispatch of each diagnostic stage."""
from t1178_control import *
P=D/'T1188_ONE_BEAT_PROTOCOL.md'
S0='748a1f04d40fb5ff3c2f8382b493adc60e82a96084621254bd7a6d413f03d259'
def freeze():
    assert sha(P)=='77d061f5d243b5c8f33f0e8fa8080f4e5e987f6f2df78374e17e6605eb750659'
    path=R/'t1187_segment_geometry'
    rh='d4db57adeafeb87df64b8ba048852f0bdb2d463408d0b2706a2dbaf1f0484301'
    assert sha(path/'RECEIPT.sha256')==rh
    pins={rel(path/'RECEIPT.sha256'):rh}
    for f in ['RECEIPT.sha256','SHA256.txt']:
        verify(pins)
        for line in (path/f).read_text().splitlines():
            assert pins.setdefault(line[66:],line[:64])==line[:64]
    assert len(pins)==3973 and load(path/'LOCAL_READBACK.json')['status_after']==S0
    assert sha(path/'RESULT.json')=='8f82ccf144b947331c2087b102f57e99a230634e5caa49a0c2dd46cd54017ae1'
    assert load(path/'CLOSEOUT.json')['actor_gate']=='NO-GO'
    assert load(path/'CLOSEOUT.json')['attempts']==dict(INDEPENDENT=1,MAIN=1,RESULT=1)
    assert pins[rel(R/'t1184_wheel_constraint/RECEIPT.sha256')]=='8eb32a72c1922f63656d1a843ddc56a376f32b40aa4c56642386f98279b8ae54'
    for f in [Path(__file__).resolve(),E/'t1188_io.py',D/'T1187_ADMISSION_HANDOFF.md',E/'t1165_compare.py',D/'T1183_ORDER_HANDOFF.md',D/'T1113_ACTOR_DECISION.md',D/'T1091_R1_NEXT_MINIMAL_DATA_CONTRACT.md']:
        assert pins.setdefault(rel(f),sha(f))==sha(f)
    ids=set(map(tuple,load(path/'REGISTRATION.json')['retired']))
    for f in path.glob('*.json'):
        if f.name in ('INDEPENDENT.json','MAIN.json','RESULT.json'):
            # Use the separately sealed identity documents, without decoding outcomes.
            d=load(path/(f.stem+'_IDENTITY.json'))
        else:d=load(f)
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
    names=sorted(p.parent.name for p in logs)
    assert all(int(hashlib.sha256(('T1091-R1-layout-split-v1|'+n.split('-V')[0]).encode()).hexdigest(),16)%100<60 for n in names)
    assert all(rel(path/n) in pins for n in ['INDEPENDENT.json','MAIN.json','RESULT.json'])
    return pins,ids,dict(parent=rel(path),read_only_inputs=True,preflight='SHA_KEYS_PARTITION_COUNT_RESOURCES',prior_receipt=rh)
if __name__=='__main__':
    roles=[[u+str(k),f] for k in (5,6) for u,f in [('COLD','t1188_cold.py'),('MAIN','t1188_main.py')]]
    roles.extend([['INDEPENDENT','t1188_audit.py'],['MAIN','t1188_score.py'],['RESULT','t1188_compare.py']])
    launch('T1188','t1188_one_beat',P,S0,freeze,roles,
        dict(MiB=96,train_only=True,physics=0,policy_queries=0,forecast_steps_per_window=57200,versions=1,windows=[5,6],
             ticks_per_route=482808,arms=572,histories=72,steer=286,blocks=143,tie=1e-10,compare=1e-9))
