import t1178_control as ctl
from t1178_control import *
S0='f6562122f49dd80a9d74c62e75628fefffe8d1780d886bd8e28a9d95093ae170'
P=D/'T1181_VISIBLE_STATE_PROTOCOL.md'
def freeze():
    assert sha(P)=='ff35ddfd072bbb9d568101a33eba476b7449385db791b18089bda0930b4cc9e4'
    p=R/'t1180_segment_residual'
    assert sha(p/'RECEIPT.sha256')=='75d9106caacb423873c055703ac1263334c97f6be07e5f2fa2c6b55b68f91b55'
    pins={rel(p/'RECEIPT.sha256'):sha(p/'RECEIPT.sha256')}
    for path in [p/'RECEIPT.sha256',p/'SHA256.txt']:
        ctl.verify(pins)
        for s in path.read_text().splitlines():assert pins.setdefault(s[66:],s[:64])==s[:64]
    file=E/'t1181_register.py'
    pins[rel(file)]=sha(file)
    assert load(p/'LOCAL_READBACK.json')['status_after']==S0
    ids=set(map(tuple,load(p/'REGISTRATION.json')['retired']))
    for f in p.glob('*.json'):
        a=load(f)
        if a.get('ticks'):ids.add((a['pid'],a['ticks']))
    for f in [E/'t1181_state.py',E/'t1178_engine.py',E.parent/'t251_actuator_recovery/actuator_support.py',R/'t1097_returns/FIELD_UNIT_MAP.json']:
        assert pins.setdefault(rel(f),sha(f))==sha(f)
    obs=list((C/'physical').glob('slot*/T1097*-B*/decisions.jsonl'))
    assert len(obs)==572 and all(rel(f) in pins for f in obs)
    return pins,ids,dict(prior=rel(p),fit=False,originals_unchanged=True)
if __name__=='__main__':
    launch('T1181','t1181_visible_state',P,S0,freeze,[["PREFLIGHT","t1181_preflight.py"],["COLD5","t1181_cold.py"],["MAIN5","t1181_main.py"],["CHECK5","t1181_check.py"],["COLD6","t1181_cold.py"],["MAIN6","t1181_main.py"],["CHECK6","t1181_check.py"],["RESULT","t1181_result.py"]],dict(MiB=160,physics_limit=2062800,policy_queries_limit=20628,init_forward_limit=2292,corrections_limit=13752,array_tests=2,TRAIN=572,windows=[5,6],no_labels=True))
