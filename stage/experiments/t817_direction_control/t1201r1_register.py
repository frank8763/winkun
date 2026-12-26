from t1178_control import *
from t1201_register import OLD,T,A,W
B=R/'t1201_motion_preflight'
P=D/'T1201R1_CONTINUATION.md'
def freeze():
    assert sha(B/'FAILURE_RECEIPT.sha256')=='a1e55f23d5ab4e2f04b7d9fd15fc376d45ab944705aec0d0218bc27bff04fc2c'
    assert len(list(B.iterdir()))==8 and not (B/'INDEPENDENT.json').exists()
    pins={rel(B/'FAILURE_RECEIPT.sha256'):sha(B/'FAILURE_RECEIPT.sha256')}
    for p in [B/'FAILURE_RECEIPT.sha256',B/'FAILURE_LEDGER.sha256']:
        verify(pins)
        for s in p.read_text().splitlines():assert pins.setdefault(s[66:],s[:64])==s[:64]
    r=load(B/'REGISTRATION.json')
    assert load(B/'FAILURE_READBACK.json')['real_rows']==0
    ids=set(map(tuple,r['retired']))
    for p in B.glob('*.json'):
        v=load(p)
        if v.get('ticks'):ids.add((v['pid'],v['ticks']))
    for f in [P,*E.glob('t1201r1_*.py')]:pins[rel(f)]=sha(f)
    assert len([p for p in pins if p.endswith('/decisions.jsonl')])==1220
    return pins,ids,dict(parent=rel(B),first_attempt_before_rows=True,previous=sha(B/'REGISTRATION.json'))
if __name__=='__main__':
    launch('T1201R1','t1201r1_motion_continuation',P,OLD,freeze,
        [['INDEPENDENT','t1201r1_cold.py'],['MAIN','t1201r1_main.py'],['RESULT','t1201r1_check.py']],
        dict(load(B/'REGISTRATION.json')['details'],MiB=60,synthetic_max_each=10))
