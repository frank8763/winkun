"""One immutable registration and a single dispatch of each diagnostic stage."""
from t1178_control import *
P=D/'T1190_TAIL_WHEEL_ACTION_PROTOCOL.md'
S0='c6a2b6e6d03717107b6ae06ccff64690b1dad943b8e7904501b63979bd0ffaa4'
def freeze():
    assert sha(P)=='6346b3963d558982e646a75d9ecccee7a3a0a2bd123b1bfc9dda1eb1dd32caf2'
    assert sha(D/'T1190_PRELAUNCH_ADDENDUM.md')=='43d6e8b747d76416a2c14437817df88aa436971f3be0600b525ff55418add581'
    path=R/'t1189_half_wheel_pose'
    rh='18c7aa3be41c3a046a12b582f4d5980e93ca94caf3395366dd54ff4f76b3b624'
    assert sha(path/'RECEIPT.sha256')==rh
    pins={rel(path/'RECEIPT.sha256'):rh}
    for f in ['RECEIPT.sha256','SHA256.txt']:
        verify(pins)
        for line in (path/f).read_text().splitlines():
            assert pins.setdefault(line[66:],line[:64])==line[:64]
    assert len(pins)==4063 and load(path/'LOCAL_READBACK.json')['status_after']==S0
    assert sha(path/'RESULT.json')=='100081c8e624cde15bb7935265b673d2b9b6b9f5c8e8059dffbc28a7e0c2a6f5'
    assert load(path/'CLOSEOUT.json')['actor_gate']=='NO-GO'
    assert load(path/'CLOSEOUT.json')['attempts']==dict(COLD5=1,MAIN5=1,COLD6=1,MAIN6=1,INDEPENDENT=1,MAIN=1,RESULT=1,METADATA_RESTORE=1)
    assert pins[rel(R/'t1184_wheel_constraint/RECEIPT.sha256')]=='8eb32a72c1922f63656d1a843ddc56a376f32b40aa4c56642386f98279b8ae54'
    for f in [Path(__file__).resolve(),D/'T1190_PRELAUNCH_ADDENDUM.md',E/'t1190_inputs.py',E/'t1189_independent.py',E/'t1189_cuda.py',E/'t1189_boundary.py',E/'t1165_compare.py',D/'T1113_ACTOR_DECISION.md',D/'T1091_R1_NEXT_MINIMAL_DATA_CONTRACT.md']:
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
    for folder in ['t1188_one_beat','t1186_wheel_tail','t1185_wheel_score','t1187_segment_geometry']:
        for tag in ['INDEPENDENT.json','MAIN.json','RESULT.json']:assert rel(R/folder/tag) in pins
    logs=list((C/'physical').glob('slot*/*/ticks.jsonl.gz'))
    assert len(logs)==len(set(f.parent.name for f in logs))==572
    assert all(rel(f) in pins for f in logs)
    names=sorted(p.parent.name for p in logs)
    assert all(int(hashlib.sha256(('T1091-R1-layout-split-v1|'+n.split('-V')[0]).encode()).hexdigest(),16)%100<60 for n in names)
    assert all(rel(path/n) in pins for n in ['INDEPENDENT.json','MAIN.json','RESULT.json'])
    return pins,ids,dict(parent=rel(path),read_only_inputs=True,preflight='SHA_KEYS_PARTITION_COUNT_RESOURCES',prior_receipt=rh)
if __name__=='__main__':
    roles=[[u+'_TAIL','t1190_snapshot.py'] for u in ('COLD','MAIN')]
    roles.extend([['INDEPENDENT','t1190_independent.py'],['MAIN','t1190_cuda.py'],['RESULT','t1190_reconcile.py']])
    launch('T1190','t1190_tail_wheel_action',P,S0,freeze,roles,
        dict(MiB=128,train_only=True,physics=0,policy_queries=0,forecast=0,origin=700,
             ticks_per_route=482808,decoded=83602,valid_increments=83083,arms=572,steer=286,blocks=143,
             tie=1e-10,compare=1e-9,window=6,ends=[750,800,850,900],pre_registration_preview='T1097-F0010-V0-B1029'))
