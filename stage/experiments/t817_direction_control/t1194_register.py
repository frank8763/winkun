"""One registration, one dispatch per step. No scores are decoded in preflight."""
from t1178_control import *
from t1192s_register import partition
P=D/'T1194_FOUR_ARM_CLOCK_PROTOCOL.md'
PRE='3078e5b081c22de36294158765b06b25a709b00816048fe598f1c4b4ee1cc344'
def freeze():
    parent=R/'t1193_steering_interaction'
    assert sha(P)=='189c72411dcf56d3a8916d59e9fcad41dae1df2db9708e4648ed117055c43906'
    rh='b369433662cf6032e617923ccfc3d0c9e3d9cf76b8c6ad96b4ac6fd59d2c4820'
    pins={rel(parent/'RECEIPT.sha256'):rh}
    for f in ['RECEIPT.sha256','SHA256.txt']:
        verify(pins)
        for x in (parent/f).read_text().splitlines():
            assert pins.setdefault(x[66:],x[:64])==x[:64]
    assert len(pins)==4235 and all(rel(f) in pins for f in parent.iterdir())
    assert load(parent/'LOCAL_READBACK.json')['status_after']==PRE==sha(S)
    assert sha(parent/'RESULT.json')=='9965da32539baca8a937248dff64d8eff005f8547b59d9c111a43e4c89bad6cc'
    c=load(parent/'CLOSEOUT.json')
    assert len(c['attempts'])==6 and not list(parent.glob('FAILURE*')) and all(k==1 for k in c['attempts'].values())
    r=load(parent/'REGISTRATION.json')
    ids=set(map(tuple,r['retired']))
    for f in parent.glob('*.json'):
        if f.stem in [v[0] for v in r['roles']]:continue
        d=load(f)
        if d.get('pid') and d.get('ticks'):ids.add((d['pid'],d['ticks']))
    for f in [Path(__file__).resolve(),E/'t1194_sources.py',D/'T1194_PRELAUNCH_NOTE.md',E/'t1099_value_r2.py',E/'t1170_cold.py',E/'t1170_components.py',E/'t1165_compare.py',E/'t1192s_register.py',
              E/'t1091_r1_exporter.py',E/'t1091_r1_cold.py',D/'T1113_ACTOR_DECISION.md',D/'T1091_R1_NEXT_MINIMAL_DATA_CONTRACT.md',
              R/'t1128_factory/ASSEMBLY_CONTRACT.json',R/'t1097_returns/FIELD_UNIT_MAP.json']:
        assert pins.setdefault(rel(f),sha(f))==sha(f)
    for sub in ['t1170_steer_boundary','t1191_cross_beat_progress','t1185_wheel_score','t1189_half_wheel_pose','t1192s_missing_terms']:
        for stem in ['INDEPENDENT','MAIN','RESULT']:assert rel(R/sub/(stem+'.json')) in pins
    rec=load(R/'t1184_wheel_constraint/COLD5.json')['findings']
    split=partition(rec)
    assert all(split[k]==r['source'][k] for k in split)
    ds=list((C/'physical').glob('slot*/*/ticks.jsonl.gz'))
    assert sorted(p.parent.name for p in ds)==sorted(rec) and all(rel(p) in pins for p in ds)
    return pins,ids,dict(parent=rel(parent),parent_receipt=rh,**split)
if __name__=='__main__':
    roles=[['COLD5','t1194_cold.py'],['MAIN5','t1194_gpu.py'],['CHECK','t1194_check.py'],
           ['INDEPENDENT','t1194_independent.py'],['MAIN','t1194_main.py'],['RESULT','t1194_reconcile.py']]
    launch('T1194','t1194_four_arm_clock',P,PRE,freeze,roles,
        dict(MiB=96,physics=0,policy_queries=0,train_only=True,from_step=501,log_rows=482808,models=2,
          arms=572,blocks=143,steer=286,pairs=286,tie=1e-10,compare=1e-9,per_arm=400,ticks_decoded=196808))
