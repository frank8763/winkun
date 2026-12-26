"""One registration, one dispatch per step. No scores are decoded in preflight."""
from t1178_control import *
from t1192s_register import partition
P=D/'T1198_BEAT_ATTITUDE_PROTOCOL.md'
PRE='2acb6f180b6691d55c0dce43b6d6be551c4bf6ea3048f07fc7736235b974334a'
def freeze():
    parent=R/'t1197_endpoint_order'
    assert sha(P)=='5101fb905335d371a2f3582b482e986ed823a42a837cde36ff063105dd939c91'
    rh='a0f263aa464257b2e137d801307b047c5403de42bf4a667aee09c52b3fd361be'
    pins={rel(parent/'RECEIPT.sha256'):rh}
    for f in ['RECEIPT.sha256','SHA256.txt']:
        verify(pins)
        for x in (parent/f).read_text().splitlines():
            assert pins.setdefault(x[66:],x[:64])==x[:64]
    assert len(pins)==4395 and all(rel(f) in pins for f in parent.iterdir())
    assert load(parent/'LOCAL_READBACK.json')['status_after']==PRE==sha(S)
    assert sha(parent/'RESULT.json')=='63e9e052c1bdcc5634ad66012a58e37f44e661c3401820651c3ff1777011b9c8'
    c=load(parent/'CLOSEOUT.json')
    assert len(c['attempts'])==6 and not list(parent.glob('FAILURE*')) and all(k==1 for k in c['attempts'].values())
    r=load(parent/'REGISTRATION.json')
    assert sha(parent/'REGISTRATION.json')=='c9d0a64d3838be604e2f4dfdbdce14ec12f9bf78b37077b565f3f70df72aec51'
    old=R/'t1195_heading_collision'
    assert len(list(old.iterdir()))==12 and all(rel(p) in pins for p in old.iterdir())
    assert not (old/'INDEPENDENT_START.json').exists()
    ids=set(map(tuple,r['retired']))
    for f in parent.glob('*.json'):
        if f.stem in [v[0] for v in r['roles']]:continue
        d=load(f)
        if d.get('pid') and d.get('ticks'):ids.add((d['pid'],d['ticks']))
    for f in [Path(__file__).resolve(),E/'t1198_sources.py',E/'t1197_sources.py',E/'t1196_sources.py',E/'t1195_sources.py',
              E/'t1182_cold.py',E/'t1182_main.py',E/'t1165_compare.py',E/'t1192s_register.py',E/'t1178_control.py',
              E/'t1189_io.py',D/'T1180_COLUMN_HANDOFF.md',D/'T1196_REMAINDER_EVENT_PROTOCOL.md',
              C/'REGISTRATION.json',R/'t1128_factory/ASSEMBLY_CONTRACT.json']:
        assert pins.setdefault(rel(f),sha(f))==sha(f)
    logs=list((C/'physical').glob('slot*/*/ticks.jsonl.gz'))
    assert len(logs)==572 and all(rel(p) in pins for p in logs)
    for d in ['t1184_wheel_constraint','t1185_wheel_score','t1192s_missing_terms','t1195s_column_recovery','t1194_four_arm_clock','t1196_remainder_event']:
        assert all(rel(p) in pins for p in (R/d).iterdir())
    assert not list(parent.glob('FAILURE*'))
    rec=load(R/'t1184_wheel_constraint/COLD5.json')['findings']
    split=partition(rec)
    assert all(split[k]==r['source'][k] for k in split)
    ds=list((C/'physical').glob('slot*/*/decisions.jsonl'))
    assert sorted(p.parent.name for p in ds)==sorted(rec) and all(rel(p) in pins for p in ds)
    return pins,ids,dict(parent=rel(parent),parent_receipt=rh,**split)
if __name__=='__main__':
    roles=[['COLD5','t1198_cold.py'],['MAIN5','t1198_gpu.py'],['CHECK','t1198_check.py'],
           ['INDEPENDENT','t1198_independent.py'],['MAIN','t1198_main.py'],['RESULT','t1198_reconcile.py']]
    launch('T1198','t1198_beat_attitude',P,PRE,freeze,roles,
        dict(MiB=96,physics=0,policy_queries=0,train_only=True,decision=5,frames=3432,contexts=128,
          arms=572,blocks=143,steer=286,pairs=858,tie=1e-10,compare=1e-9,per_arm=400,ticks_per_route=482808,max_new_projections=2050048,beats=4,observed_rewards=196808))
