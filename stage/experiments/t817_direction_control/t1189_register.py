"""One immutable registration and a single dispatch of each diagnostic stage."""
from t1178_control import *
P=D/'T1189_HALF_WHEEL_POSE_PROTOCOL.md'
S0='bce47493a9bca3f82e750d3dad760d045eadfd749b19941caeece90086eb2570'
def freeze():
    assert sha(P)=='f7fd75142700b4f649c75e529980f03d2f2b5fffec876618e23329b6eb1bd4dc'
    assert sha(D/'T1189_PRELAUNCH_ADDENDUM.md')=='d2a3d2b916c16ad8f37d211c32891f660ba03f263d3da4fc6442502bd3d46797'
    path=R/'t1188_one_beat'
    rh='e1a1f495728cbe483185a0412a190590ba7d6a2c8ca908492d6bc31ba423b07c'
    assert sha(path/'RECEIPT.sha256')==rh
    pins={rel(path/'RECEIPT.sha256'):rh}
    for f in ['RECEIPT.sha256','SHA256.txt']:
        verify(pins)
        for line in (path/f).read_text().splitlines():
            assert pins.setdefault(line[66:],line[:64])==line[:64]
    assert len(pins)==4013 and load(path/'LOCAL_READBACK.json')['status_after']==S0
    assert sha(path/'RESULT.json')=='e68d596d834ffc0c4f7b2a309d0dfc9ce75af111f91af1a22a3a0ca38a95204f'
    assert load(path/'CLOSEOUT.json')['actor_gate']=='NO-GO'
    assert load(path/'CLOSEOUT.json')['attempts']==dict(COLD5=1,MAIN5=1,COLD6=1,MAIN6=1,INDEPENDENT=1,MAIN=1,RESULT=1)
    assert pins[rel(R/'t1184_wheel_constraint/RECEIPT.sha256')]=='8eb32a72c1922f63656d1a843ddc56a376f32b40aa4c56642386f98279b8ae54'
    for f in [Path(__file__).resolve(),D/'T1189_PRELAUNCH_ADDENDUM.md',D/'T1188_ONE_BEAT_STATUS_ENTRY.md',E/'t1189_io.py',E/'t1189_cold.py',E/'t1189_main.py',E/'t1189_audit.py',E/'t1189_boundary.py',D/'T1187_ADMISSION_HANDOFF.md',E/'t1165_compare.py',D/'T1183_ORDER_HANDOFF.md',D/'T1113_ACTOR_DECISION.md',D/'T1091_R1_NEXT_MINIMAL_DATA_CONTRACT.md']:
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
    for folder in ['t1186_wheel_tail','t1185_wheel_score','t1187_segment_geometry']:
        for tag in ['INDEPENDENT.json','MAIN.json','RESULT.json']:assert rel(R/folder/tag) in pins
    logs=list((C/'physical').glob('slot*/*/ticks.jsonl.gz'))
    assert len(logs)==len(set(f.parent.name for f in logs))==572
    assert all(rel(f) in pins for f in logs)
    names=sorted(p.parent.name for p in logs)
    assert all(int(hashlib.sha256(('T1091-R1-layout-split-v1|'+n.split('-V')[0]).encode()).hexdigest(),16)%100<60 for n in names)
    assert all(rel(path/n) in pins for n in ['INDEPENDENT.json','MAIN.json','RESULT.json'])
    return pins,ids,dict(parent=rel(path),read_only_inputs=True,preflight='SHA_KEYS_PARTITION_COUNT_RESOURCES',prior_receipt=rh)
if __name__=='__main__':
    roles=[[u+str(k),'t1189_snapshot.py'] for k in (5,6) for u in ('COLD','MAIN')]
    roles.extend([['INDEPENDENT','t1189_independent.py'],['MAIN','t1189_cuda.py'],['RESULT','t1189_reconcile.py']])
    launch('T1189','t1189_half_wheel_pose',P,S0,freeze,roles,
        dict(MiB=128,train_only=True,physics=0,policy_queries=0,forecast=0,sealed_points_per_window=57772,
             ticks_per_route=482808,arms=572,histories=72,steer=286,blocks=143,tie=1e-10,compare=1e-9,windows=[5,6],halves=[50,100]))
