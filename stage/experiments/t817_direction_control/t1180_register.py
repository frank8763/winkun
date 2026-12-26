import t1178_control as ctl
from t1178_control import *
S0='58f01b8fef0764be610f4e03a98dec42546def6c22d7754ba2e70b31350c4208'
P=D/'T1180_SEGMENT_RESIDUAL_PROTOCOL.md'
def freeze():
    assert sha(P)=='8ab2e2ade89456a63e8ce60189f0762850d909707e86da71a917b4a5aef0c781'
    p=R/'t1179_ego_score'
    assert sha(p/'RECEIPT.sha256')=='b3a8aa9983e23901fb29ab50029d102398a8c3e3edca4320e98aff3cf7235acb'
    pins={rel(p/'RECEIPT.sha256'):sha(p/'RECEIPT.sha256')}
    for path in [p/'RECEIPT.sha256',p/'SHA256.txt']:
        ctl.verify(pins)
        for s in path.read_text().splitlines():assert pins.setdefault(s[66:],s[:64])==s[:64]
    file=E/'t1180_register.py'
    pins[rel(file)]=sha(file)
    assert load(p/'LOCAL_READBACK.json')['status_after']==S0
    ids=set(map(tuple,load(p/'REGISTRATION.json')['retired']))
    for f in p.glob('*.json'):
        a=load(f)
        if a.get('ticks'):ids.add((a['pid'],a['ticks']))
    assert load(p/'RESULT.json')['training_authorized'] is False
    assert rel(E/'t1165_compare.py') in pins
    return pins,ids,dict(prior=rel(p),fit=False,originals_unchanged=True)
if __name__=='__main__':
    launch('T1180','t1180_segment_residual',P,S0,freeze,[["INDEPENDENT","t1180_cold.py"],["MAIN","t1180_main.py"],["RESULT","t1180_compare.py"]],dict(MiB=24,physics=0,policy_queries=0,rows=572,pairs=286,blocks=143,train_only=True))
