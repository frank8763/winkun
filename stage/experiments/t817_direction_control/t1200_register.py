"""One registration, one dispatch per step. No scores are decoded in preflight."""
from t1178_control import *
from t1192s_register import partition
P=D/'T1200_GAP_CHANNELS_PROTOCOL.md'
PRE='448f0cccf9f8c888e86d7236a4005a6abaf60dbbdc640be0b1c61d889d6216ee'
def freeze():
    parent=R/'t1199_tail_yaw'
    assert sha(P)=='db20ec89f3793973dfacc7b69f2758519783292d54d5de347f2a62fabc1db264'
    rh='51bf1a8cc2ea7935bcffec438db74b69ade491de00b52cc8770241df489a2e9e'
    pins={rel(parent/'RECEIPT.sha256'):rh}
    for f in ['RECEIPT.sha256','SHA256.txt']:
        verify(pins)
        for x in (parent/f).read_text().splitlines():
            assert pins.setdefault(x[66:],x[:64])==x[:64]
    assert len(pins)==4469 and all(rel(f) in pins for f in parent.iterdir())
    assert load(parent/'LOCAL_READBACK.json')['status_after']==PRE==sha(S)
    assert sha(parent/'RESULT.json')=='8634d09175823390c4995db95c5f2083682904b9a4f706d369791ca25ae38461'
    c=load(parent/'CLOSEOUT.json')
    assert len(c['attempts'])==6 and not list(parent.glob('FAILURE*')) and all(k==1 for k in c['attempts'].values())
    r=load(parent/'REGISTRATION.json')
    assert sha(parent/'REGISTRATION.json')=='adeefe0e9cdd5f1dca6766a2eb90455bfa7547d1c54a73210cc3c54fe8173967'
    old=R/'t1195_heading_collision'
    assert len(list(old.iterdir()))==12 and all(rel(p) in pins for p in old.iterdir())
    assert not (old/'INDEPENDENT_START.json').exists()
    ids=set(map(tuple,r['retired']))
    for f in parent.glob('*.json'):
        if f.stem in [v[0] for v in r['roles']]:continue
        d=load(f)
        if d.get('pid') and d.get('ticks'):ids.add((d['pid'],d['ticks']))
    for f in [Path(__file__).resolve(),E/'t1200_sources.py',E/'t1197_sources.py',E/'t1196_sources.py',E/'t1195_sources.py',
              E/'t1182_cold.py',E/'t1182_main.py',E/'t1165_compare.py',E/'t1192s_register.py',E/'t1178_control.py',
              E/'t1189_io.py',D/'T1180_COLUMN_HANDOFF.md',D/'T1196_REMAINDER_EVENT_PROTOCOL.md',
              C/'REGISTRATION.json',R/'t1128_factory/ASSEMBLY_CONTRACT.json']:
        assert pins.setdefault(rel(f),sha(f))==sha(f)
    logs=list((C/'physical').glob('slot*/*/ticks.jsonl.gz'))
    assert len(logs)==572 and all(rel(p) in pins for p in logs)
    for d in ['t1197_endpoint_order','t1184_wheel_constraint','t1185_wheel_score','t1192s_missing_terms','t1195s_column_recovery','t1194_four_arm_clock','t1196_remainder_event']:
        assert all(rel(p) in pins for p in (R/d).iterdir())
    assert not list(parent.glob('FAILURE*'))
    for folder in ('t1178_ego','t1181_visible_state','t1184_wheel_constraint','t1192s_missing_terms','t1195_heading_collision','t1197_endpoint_order','t1199_tail_yaw'):
        for tag in ['COLD5','MAIN5']:
            for ext in ('.npy','.json'):assert rel(R/folder/(tag+ext)) in pins
    rec=load(R/'t1184_wheel_constraint/COLD5.json')['findings']
    split=partition(rec)
    assert all(split[k]==r['source'][k] for k in split)
    ds=list((C/'physical').glob('slot*/*/decisions.jsonl'))
    assert sorted(p.parent.name for p in ds)==sorted(rec) and all(rel(p) in pins for p in ds)
    return pins,ids,dict(parent=rel(parent),parent_receipt=rh,**split)
if __name__=='__main__':
    roles=[['COLD5','t1200_cold.py'],['MAIN5','t1200_gpu.py'],['CHECK','t1200_check.py'],
           ['INDEPENDENT','t1200_independent.py'],['MAIN','t1200_main.py'],['RESULT','t1200_reconcile.py']]
    launch('T1200','t1200_gap_channels',P,PRE,freeze,roles,
        dict(MiB=96,physics=0,policy_queries=0,train_only=True,decision=5,frames=3432,sources=3,
          arms=572,blocks=143,steer=286,pairs=858,tie=1e-10,compare=1e-9,per_arm=400,ticks_per_route=0,max_new_projections=228800,changed_beats=[3,4],source_nodes=401))
