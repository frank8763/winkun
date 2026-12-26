"""Independent TRAIN library. No observations from other splits."""
from t1162_control import E,R,D,ROOT,load,sha,rel,launch
PRIOR='58a3d720fdb5b7416ad62937a9f48c24dec0320fc4088a744dce11b7495a68e8'
P=D/'T1166_TRAIN_COVERAGE_PROTOCOL.md'
def freeze():
    assert sha(P)=='ac2957a61a002477133b07d4a61d7544143d07891f7c8c48e7853358b37cd368'
    prev=R/'t1165_alias_connectivity'
    pins={}
    def bind(f,h=None):
        v=sha(f)
        assert h is None or v==h,f
        assert pins.setdefault(rel(f),v)==v
    bind(prev/'RECEIPT.sha256','1e0bf088bf6a16fbc99505a23c7c47deaea641f6ca3110b95de95b853b49fdf4')
    for p in [prev/'RECEIPT.sha256',prev/'SHA256.txt']:
        for l in p.read_text().splitlines():bind(ROOT/l[66:],l[:64])
    assert load(prev/'LOCAL_READBACK.json')['status_after']==PRIOR
    assert load(prev/'RESULT.json')['status']=='PASS_INDEPENDENT_DIAGNOSIS_ACTOR_NO_GO'
    origin=R/'t1097_returns'
    bind(origin/'REGISTRATION.json','e26dd1aa0d99c92744f309bc1eab21e7dfb2e88d7825ccd4ea219c1ecd0bd985')
    for n,h in load(origin/'REGISTRATION.json')['sources'].items():bind(ROOT/n,h)
    for w in ['zero','verify']:bind(origin/w/'RESULT.json','a6da109fa0eb08e10a5112a8e03ed72debca0299fa56f4e413a6307ab4f35b93')
    for s in ['T1098_READOUT_PROTOCOL','T1148_RANK_PROTOCOL','T1113_ACTOR_DECISION','T1091_MIN_REV1_PROTOCOL']:bind(D/(s+'.md'))
    for f in ['t1166_register.py','t1165_compare.py','t1098_data.py']:bind(E/f)
    ids=set(tuple(p) for p in load(prev/'REGISTRATION.json')['retired'])
    for f in prev.glob('*.json'):
        z=load(f)
        if z.get('ticks'):ids.add((z['pid'],z['ticks']))
    return pins,ids,dict(radius=.0618029965255788,train_rows=2214,development_samples=0,calibration_samples=0,
                         grid=[8,22],max_physical_this_task=0,old_refs_unchanged=True)
if __name__=='__main__':
    launch('T1166','t1166_train_cover',P,PRIOR,freeze,
        [('INDEPENDENT','t1166_cold.py'),('MAIN','t1166_grid.py'),('RESULT','t1166_compare.py')],
        dict(max_centers=176,max_old_refs=360,history_blocks=143,max_planned_arms=572,numeric_tolerance=1e-9))
