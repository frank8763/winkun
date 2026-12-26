"""One registration, one dispatch per step. No scores are decoded in preflight."""
from t1178_control import *
from t1192s_register import partition
P=D/'T1196_REMAINDER_EVENT_PROTOCOL.md'
PRE='68fef6b22ce8a5d7274d408e2bc15bc3bb7fbc59803d98e4d2b0a32f660e9f20'
def freeze():
    parent=R/'t1195s_column_recovery'
    assert sha(P)=='3c42f17d44d53bd5bcdd5b7294cd39745c1c876c5875b234a27ca4cd9042d934'
    rh='75ac28cf4b477555f3debc50a159e5069fd74be3daca32382319fbaad9e0d2ef'
    pins={rel(parent/'RECEIPT.sha256'):rh}
    for f in ['RECEIPT.sha256','SHA256.txt']:
        verify(pins)
        for x in (parent/f).read_text().splitlines():
            assert pins.setdefault(x[66:],x[:64])==x[:64]
    assert len(pins)==4323 and all(rel(f) in pins for f in parent.iterdir())
    assert load(parent/'LOCAL_READBACK.json')['status_after']==PRE==sha(S)
    assert sha(parent/'RESULT.json')=='702e643d239f34d33a2a2de183c9eab166f9644a12ee1cfa318514e6bd43f35f'
    c=load(parent/'CLOSEOUT.json')
    assert len(c['attempts'])==5 and not list(parent.glob('FAILURE*')) and all(k==1 for k in c['attempts'].values())
    r=load(parent/'REGISTRATION.json')
    assert sha(parent/'REGISTRATION.json')=='9b58fcaca7ecdb3d5f4beb6860f0c4e70b5e6f585c57a5856d134a01091129ee'
    old=R/'t1195_heading_collision'
    assert len(list(old.iterdir()))==12 and all(rel(p) in pins for p in old.iterdir())
    assert not (old/'INDEPENDENT_START.json').exists()
    ids=set(map(tuple,r['retired']))
    for f in parent.glob('*.json'):
        if f.stem in [v[0] for v in r['roles']]:continue
        d=load(f)
        if d.get('pid') and d.get('ticks'):ids.add((d['pid'],d['ticks']))
    for f in [Path(__file__).resolve(),E/'t1196_sources.py',D/'T1179_EGO_SCORE_PROTOCOL.md',E/'t1182_cold.py',E/'t1182_main.py',E/'t1098_data.py',E/'t1098_fit.py',E/'t1098_precheck.py',E/'t1098_independent.py',R/'t1099_value_r2/model4.json',ROOT/'stage/runtime/mk-mini/training/e2e_phase10_lidar_v7_curriculum/phase10_stage1a_dense_env.py',D/'T1194_PRELAUNCH_NOTE.md',E/'t1099_value_r2.py',E/'t1170_cold.py',E/'t1170_components.py',E/'t1165_compare.py',E/'t1192s_register.py',
              E/'t1091_r1_exporter.py',E/'t1091_r1_cold.py',D/'T1113_ACTOR_DECISION.md',D/'T1091_R1_NEXT_MINIMAL_DATA_CONTRACT.md',
              R/'t1128_factory/ASSEMBLY_CONTRACT.json',R/'t1097_returns/FIELD_UNIT_MAP.json']:
        assert pins.setdefault(rel(f),sha(f))==sha(f)
    for sub in ['t1170_steer_boundary','t1191_cross_beat_progress','t1185_wheel_score','t1189_half_wheel_pose','t1192s_missing_terms']:
        for stem in ['INDEPENDENT','MAIN','RESULT']:assert rel(R/sub/(stem+'.json')) in pins
    rec=load(R/'t1184_wheel_constraint/COLD5.json')['findings']
    split=partition(rec)
    assert all(split[k]==r['source'][k] for k in split)
    ds=list((C/'physical').glob('slot*/*/decisions.jsonl'))
    assert sorted(p.parent.name for p in ds)==sorted(rec) and all(rel(p) in pins for p in ds)
    return pins,ids,dict(parent=rel(parent),parent_receipt=rh,**split)
if __name__=='__main__':
    roles=[['COLD5','t1196_cold.py'],['MAIN5','t1196_gpu.py'],['CHECK','t1196_check.py'],
           ['INDEPENDENT','t1196_independent.py'],['MAIN','t1196_main.py'],['RESULT','t1196_reconcile.py']]
    launch('T1196','t1196_remainder_event',P,PRE,freeze,roles,
        dict(MiB=96,physics=0,policy_queries=0,train_only=True,decision=5,frames=3432,cells=4,
          arms=572,blocks=143,steer=286,pairs=858,tie=1e-10,compare=1e-9,per_arm=400,ticks_decoded=0,extra_collision_geometry=0,component_count=7,beams=48))
