"""One immutable registration and a single dispatch of each diagnostic stage."""
from t1178_control import *
P=D/'T1191_CROSS_BEAT_PROGRESS_PROTOCOL.md'
S0='4ce6afaa7922d3e5ed114cde904e79f688b88dd946e92e2a2bbafc4fcd4adb8f'
def freeze():
    assert sha(P)=='0385ffc2f59a85cc61166e4ea184fff25ccffb57763377d2d972fb08156316fb'
    assert sha(D/'T1190_PRELAUNCH_ADDENDUM.md')=='43d6e8b747d76416a2c14437817df88aa436971f3be0600b525ff55418add581'
    path=R/'t1190_tail_wheel_action'
    rh='bcc29ef9812eba3bd166aa84f2ffb913ff17e928816c69ba3bb348e704aa441e'
    assert sha(path/'RECEIPT.sha256')==rh
    pins={rel(path/'RECEIPT.sha256'):rh}
    for f in ['RECEIPT.sha256','SHA256.txt']:
        verify(pins)
        for line in (path/f).read_text().splitlines():
            assert pins.setdefault(line[66:],line[:64])==line[:64]
    assert len(pins)==4095 and load(path/'LOCAL_READBACK.json')['status_after']==S0
    assert sha(path/'RESULT.json')=='afeac287a4c55b2f0783ae467c6256500e001044f6a7bd8352a28a46d8f0557b'
    assert load(path/'CLOSEOUT.json')['actor_gate']=='NO-GO'
    assert load(path/'CLOSEOUT.json')['attempts']==dict(COLD_TAIL=1,MAIN_TAIL=1,INDEPENDENT=1,MAIN=1,RESULT=1)
    assert pins[rel(R/'t1184_wheel_constraint/RECEIPT.sha256')]=='8eb32a72c1922f63656d1a843ddc56a376f32b40aa4c56642386f98279b8ae54'
    for f in [Path(__file__).resolve(),D/'T1190_PRELAUNCH_ADDENDUM.md',E/'t1191_inputs.py',E/'t1189_independent.py',E/'t1189_cuda.py',E/'t1189_boundary.py',E/'t1165_compare.py',D/'T1113_ACTOR_DECISION.md',D/'T1091_R1_NEXT_MINIMAL_DATA_CONTRACT.md']:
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
    for folder in ['t1189_half_wheel_pose','t1188_one_beat','t1186_wheel_tail','t1185_wheel_score','t1187_segment_geometry']:
        for tag in ['INDEPENDENT.json','MAIN.json','RESULT.json']:assert rel(R/folder/tag) in pins
    for u in ['COLD_VALUE','CUDA_VALUE']:assert rel(R/'t1185_wheel_score'/(u+'.json')) in pins
    logs=list((C/'physical').glob('slot*/*/ticks.jsonl.gz'))
    assert len(logs)==len(set(f.parent.name for f in logs))==572
    assert all(rel(f) in pins for f in logs)
    names=sorted(p.parent.name for p in logs)
    assert all(int(hashlib.sha256(('T1091-R1-layout-split-v1|'+n.split('-V')[0]).encode()).hexdigest(),16)%100<60 for n in names)
    assert all(rel(path/n) in pins for n in ['INDEPENDENT.json','MAIN.json','RESULT.json'])
    return pins,ids,dict(parent=rel(path),read_only_inputs=True,preflight='SHA_KEYS_PARTITION_COUNT_RESOURCES',prior_receipt=rh)
if __name__=='__main__':
    roles=[[u+'5','t1191_snapshot.py'] for u in ('COLD','MAIN')]
    roles.extend([['INDEPENDENT','t1191_independent.py'],['MAIN','t1191_cuda.py'],['RESULT','t1191_reconcile.py']])
    launch('T1191','t1191_cross_beat_progress',P,S0,freeze,roles,
        dict(MiB=128,train_only=True,physics=0,policy_queries=0,forecast=0,source_step=500,origin=600,
             ticks_per_route=482808,decoded=140180,valid_increments=139608,arms=572,histories=72,steer=286,blocks=143,
             tie=1e-10,compare=1e-9,window=5,ends=[650,700,750,800,850,900]))
