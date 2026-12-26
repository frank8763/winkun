import t1178_control as ctl
from t1178_control import *
S0='c7fe9b11df5a7d29879a64d8fd8a3bcc197dc0cef7967f94e29a8d18dc6c28e3'
P=D/'T1184_WHEEL_CONSTRAINT_PROTOCOL.md'
def freeze():
    assert sha(P)=='2f828386b40bb9581ab4e35d8b6dfe5ba9d9bb83c1786b4bff420af5c687d5eb'
    p=R/'t1183_horizon_residual'
    assert sha(p/'RECEIPT.sha256')=='f346bfa38aa8203d6ae874b4e38c5c77df12bc899de600ae190e3262e99baae0'
    pins={rel(p/'RECEIPT.sha256'):sha(p/'RECEIPT.sha256')}
    for path in [p/'RECEIPT.sha256',p/'SHA256.txt']:
        ctl.verify(pins)
        for s in path.read_text().splitlines():assert pins.setdefault(s[66:],s[:64])==s[:64]
    file=E/'t1184_register.py'
    pins[rel(file)]=sha(file)
    assert load(p/'LOCAL_READBACK.json')['status_after']==S0
    ids=set(map(tuple,load(p/'REGISTRATION.json')['retired']))
    for f in p.glob('*.json'):
        a=load(f)
        if a.get('ticks'):ids.add((a['pid'],a['ticks']))
    for f in [E/'t1184_wheel.py',E/'t1181_state.py',E/'t1181_cold.py',E/'t1181_main.py',E/'t1178_engine.py',E.parent/'t251_actuator_recovery/actuator_support.py',R/'t1097_returns/FIELD_UNIT_MAP.json']:
        assert pins.setdefault(rel(f),sha(f))==sha(f)
    obs=list((C/'physical').glob('slot*/T1097*-B*/decisions.jsonl'))
    assert len(obs)==572 and all(rel(f) in pins for f in obs)
    return pins,ids,dict(prior=rel(p),fit=False,originals_unchanged=True)
if __name__=='__main__':
    launch('T1184','t1184_wheel_constraint',P,S0,freeze,[["PREFLIGHT","t1184_preflight.py"],["COLD5","t1184_cold.py"],["MAIN5","t1184_main.py"],["CHECK5","t1184_check.py"],["COLD6","t1184_cold.py"],["MAIN6","t1184_main.py"],["CHECK6","t1184_check.py"],["RESULT","t1184_result.py"]],dict(MiB=160,physics_limit=2062800,policy_queries_limit=20628,init_forward_limit=2292,corrections_limit=13752,wheel_updates=2292,array_tests=2,TRAIN=572,windows=[5,6],no_labels=True))
